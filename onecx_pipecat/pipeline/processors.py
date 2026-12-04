"""Small OneCX processors around the Pipecat pipeline."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from pipecat.frames.frames import (
    CancelFrame,
    CancelWorkerFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    OutputTransportMessageUrgentFrame,
    ProposedUserStartedSpeakingFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from onecx_pipecat.pipeline.captions import CaptionMessageFrame
from onecx_pipecat.pipeline.serializer import AUDIO_TOO_LARGE, BAD_COMMAND, wire_event
from onecx_pipecat.protocol import (
    Command,
    ContextUpdate,
    ErrorEvent,
    Event,
    RefreshToken,
    StopSession,
    decode_command,
)

Emit = Callable[[Event], Awaitable[None]]


class SessionControl(FrameProcessor):
    """Handles ``refresh_token`` / ``stop`` / ``context_update`` and malformed commands.

    An oversized audio message (flagged by the serializer) ends the session through
    ``audio_too_large``.
    """

    def __init__(
        self,
        dispatch: Callable[[Command], Awaitable[list[Event]]],
        emit: Emit,
        audio_too_large: Callable[[], None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(name="SessionControl", **kwargs)
        self._dispatch = dispatch
        self._emit = emit
        self._audio_too_large = audio_too_large

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if not isinstance(frame, InputTransportMessageFrame):
            await self.push_frame(frame, direction)
            return
        message = frame.message if isinstance(frame.message, dict) else BAD_COMMAND
        if message == AUDIO_TOO_LARGE and self._audio_too_large is not None:
            self._audio_too_large()
            return
        command = decode_command(message)
        if not isinstance(command, RefreshToken | StopSession | ContextUpdate):
            await self._emit(ErrorEvent(code="bad_command", message="malformed command"))
        elif isinstance(command, StopSession):
            await self._dispatch(command)
            await self.push_frame(
                CancelWorkerFrame(reason="client_stopped"), FrameDirection.UPSTREAM
            )
        else:
            for event in await self._dispatch(command):
                await self._emit(event)


class PersistenceGate(FrameProcessor):
    """Takes no new user turns while conversation persistence is failing.

    Until the failed write was retried successfully the durable history would
    fall behind the conversation, so user audio and client turn starts are
    dropped before speech recognition and VAD. A turn already in progress may
    still end, control commands still pass, and a reply already streaming
    finishes; its writes queue behind the retry.
    """

    def __init__(self, blocked: Callable[[], bool], **kwargs) -> None:
        super().__init__(name="PersistenceGate", **kwargs)
        self._blocked = blocked

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if (
            direction is FrameDirection.DOWNSTREAM
            and isinstance(frame, InputAudioRawFrame | ProposedUserStartedSpeakingFrame)
            and self._blocked()
        ):
            return
        await self.push_frame(frame, direction)


class WireEvents(FrameProcessor):
    """Mirrors client-visible frames as transport messages, then passes the frame on.

    The output transport only serializes interruptions, transport messages and
    audio, so frames like transcripts, captions and bot speaking state need an
    explicit transport message. It is urgent: sent immediately, not queued
    behind the audio that the output transport paces in real time.
    """

    def __init__(self, *, urgent: tuple[type[Frame], ...], **kwargs) -> None:
        super().__init__(name="WireEvents", **kwargs)
        self._urgent = urgent
        self._response_active = False

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction is FrameDirection.DOWNSTREAM and isinstance(frame, LLMFullResponseStartFrame):
            self._response_active = True
        elif direction is FrameDirection.DOWNSTREAM and isinstance(
            frame, InterruptionFrame | CancelFrame | CancelWorkerFrame
        ):
            self._response_active = False
        eligible = not isinstance(frame, TTSTextFrame) or self._response_active
        if (
            eligible
            and isinstance(frame, self._urgent)
            and (event := wire_event(frame)) is not None
        ):
            message = event.model_dump()
            if isinstance(frame, TTSTextFrame):
                await self.push_frame(
                    CaptionMessageFrame(message=message, context_id=frame.context_id)
                )
            else:
                await self.push_frame(OutputTransportMessageUrgentFrame(message=message))
        await self.push_frame(frame, direction)
        if direction is FrameDirection.DOWNSTREAM and isinstance(frame, LLMFullResponseEndFrame):
            self._response_active = False
