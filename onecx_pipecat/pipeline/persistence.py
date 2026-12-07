"""Wire aggregator events to persistence and bound save-task teardown.

``ReplyTracker`` owns user-turn and reply lifecycle; ``_ContextSync`` coordinates
context updates and save completion across pipeline boundaries, and the one
after the LLM marks where each LLM response starts. ``_ReplyBinding`` sits
after the TTS and binds each TTS turn's ``context_id`` to its reply, so the
captions the transport delivers extend the right reply's checkpoint.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine
from typing import TYPE_CHECKING

from pipecat.frames.frames import (
    CancelFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseStartFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from onecx_pipecat.pipeline.captions import CaptionLedger
from onecx_pipecat.pipeline.entries import EntryWriter
from onecx_pipecat.pipeline.processors import Emit
from onecx_pipecat.pipeline.replies import ReplyTracker, UserTurn

if TYPE_CHECKING:
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMAssistantAggregator,
        LLMUserAggregator,
    )


logger = logging.getLogger(__name__)
_TEARDOWN_SAVE_TIMEOUT_SECS = 20


class _ContextSync(FrameProcessor):
    """Wait for interrupted reply reconciliation before passing context frames."""

    def __init__(
        self,
        replies: ReplyTracker,
        *,
        direction: FrameDirection,
        capture: Callable[[LLMContext], None] | None = None,
        marks_responses: bool = False,
    ) -> None:
        super().__init__(name=f"ContextSync-{direction.name}")
        self._replies = replies
        self._direction = direction
        self._capture = capture
        self._marks_responses = marks_responses
        self._saves: dict[asyncio.Task[None], tuple[UserTurn | None, str]] = {}
        self._completions: dict[asyncio.Event, tuple[UserTurn | None, str]] = {}

    def save_interrupted(
        self, save: Coroutine[object, object, None], turn: UserTurn | None, name: str
    ) -> None:
        self.track_save(asyncio.create_task(save), turn, name)

    def track_save(self, task: asyncio.Task, turn: UserTurn | None, name: str) -> None:
        self._saves[task] = (turn, name)

        def finish(completed: asyncio.Task) -> None:
            self._saves.pop(completed, None)
            if completed.cancelled():
                logger.debug("Owned assistant persistence task was cancelled")
            elif failure := completed.exception():
                logger.error(
                    "Owned assistant persistence task failed",
                    exc_info=(type(failure), failure, failure.__traceback__),
                )

        task.add_done_callback(finish)

    def track_completion(self, completion: asyncio.Event, turn: UserTurn | None, name: str) -> None:
        self._completions[completion] = (turn, name)

    async def wait_for_saves(self) -> None:
        while self._saves or any(not completion.is_set() for completion in self._completions):
            # A finished task may still wait for its done callback; awaiting it
            # again would not yield to the loop, so drop it here.
            for done in [task for task in self._saves if task.done()]:
                self._saves.pop(done, None)
            tasks = list(self._saves)
            completions = [
                completion for completion in self._completions if not completion.is_set()
            ]
            if tasks:
                await asyncio.gather(*(asyncio.shield(task) for task in tasks))
            if completions:
                await asyncio.gather(*(completion.wait() for completion in completions))
        self._completions.clear()

    async def wait_for_prior_saves(self, turn: UserTurn) -> None:
        """Wait until every earlier reply has queued its terminal write (or decided on none).

        Durability is not awaited: the writer keeps queued writes in order.
        """
        prior_completions = [
            completion
            for completion, (saved_turn, _) in self._completions.items()
            if saved_turn is not turn
        ]
        if prior_completions:
            await asyncio.gather(*(completion.wait() for completion in prior_completions))
            for completion in prior_completions:
                self._completions.pop(completion, None)

    async def wait_for_teardown_saves(self) -> None:
        """Wait for the replies' saves, or only until they are queued while the writer is blocked.

        A blocked writer keeps its queued writes (the session settles them after
        the run), so teardown does not wait for their acknowledgements.
        """
        saves = asyncio.ensure_future(self.wait_for_saves())
        blocked = asyncio.ensure_future(self._replies.writer.wait_blocked())
        try:
            await asyncio.wait({saves, blocked}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            blocked.cancel()
        if saves.done():
            saves.result()
            return
        saves.cancel()
        pending = [completion for completion in self._completions if not completion.is_set()]
        if pending:
            await asyncio.gather(*(completion.wait() for completion in pending))
        for task in list(self._saves):
            task.cancel()
        self._completions.clear()

    async def cleanup(self) -> None:
        try:
            await asyncio.wait_for(
                self.wait_for_teardown_saves(), timeout=_TEARDOWN_SAVE_TIMEOUT_SECS
            )
        except TimeoutError:
            pending = {
                name
                for completion, (_, name) in self._completions.items()
                if not completion.is_set()
            }
            pending.update(name for _, name in self._saves.values())
            logger.error(
                "Timed out waiting for assistant persistence; pending replies: %s",
                ", ".join(sorted(pending)) or "unknown",
            )
            for task in self._saves:
                task.cancel()
            for completion in self._completions:
                completion.set()
            self._completions.clear()
        finally:
            await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if (
            isinstance(frame, InterruptionFrame | CancelFrame)
            and direction is FrameDirection.DOWNSTREAM
        ):
            self._replies.begin_reconciliation(frame.id)
        elif (
            self._marks_responses
            and isinstance(frame, LLMFullResponseStartFrame)
            and direction is FrameDirection.DOWNSTREAM
        ):
            self._replies.on_llm_response_start(frame.id)
        elif isinstance(frame, LLMContextFrame) and direction is self._direction:
            await self._replies.wait_for_reconciliation()
            if self._capture is not None:
                self._capture(frame.context)
        await self.push_frame(frame, direction)


class _ReplyBinding(FrameProcessor):
    """After the TTS: binds each TTS turn's caption ``context_id`` to its reply.

    The TTS passes a response start frame on before that turn's text frames,
    so the first text frame of a context belongs to the last start seen.
    """

    def __init__(self, replies: ReplyTracker) -> None:
        super().__init__(name="ReplyBinding")
        self._replies = replies

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction is FrameDirection.DOWNSTREAM:
            if isinstance(frame, LLMFullResponseStartFrame):
                self._replies.on_tts_response_start(frame.id)
            elif isinstance(frame, TTSTextFrame):
                self._replies.bind_caption_context(frame.context_id)
            elif isinstance(frame, InterruptionFrame | CancelFrame):
                self._replies.reset_tts_response()
        await self.push_frame(frame, direction)


def attach_persistence(
    user: LLMUserAggregator,
    assistant: LLMAssistantAggregator,
    writer: EntryWriter,
    emit: Emit,
    *,
    key_prefix: str,
    captions: CaptionLedger,
    context: LLMContext,
    fatal_context_failure: Callable[[Exception], Awaitable[None]],
) -> tuple[FrameProcessor, FrameProcessor, FrameProcessor]:
    """Hook the aggregators and captions to the writer.

    Returns the context syncs before and after the LLM and the reply binding
    that goes right after the TTS.
    """
    replies = ReplyTracker(
        writer,
        emit,
        key_prefix=key_prefix,
        captions=captions,
        context=context,
        fatal_context_failure=fatal_context_failure,
    )
    downstream_sync = _ContextSync(
        replies, direction=FrameDirection.DOWNSTREAM, capture=replies.capture_inference
    )
    upstream_sync = _ContextSync(
        replies,
        direction=FrameDirection.UPSTREAM,
        capture=replies.capture_followup,
        marks_responses=True,
    )
    replies.attach_context_syncs(downstream_sync, upstream_sync)
    captions.on_delivered = replies.on_caption_delivered

    user.event_handler("on_before_push_frame")(replies.before_user_push)
    user.event_handler("on_user_turn_started")(replies.on_user_turn_started)
    user.event_handler("on_user_turn_stopped")(replies.on_user_turn_stopped)
    assistant.event_handler("on_assistant_turn_started")(replies.on_assistant_turn_started)
    assistant.event_handler("on_before_process_frame")(replies.before_assistant_frame)
    assistant.event_handler("on_after_process_frame")(replies.after_assistant_frame)
    assistant.event_handler("on_assistant_turn_stopped")(replies.on_assistant_turn_stopped)

    return downstream_sync, upstream_sync, _ReplyBinding(replies)
