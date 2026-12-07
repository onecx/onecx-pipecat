"""Transport-neutral voice-session state machine.

``VoiceSession`` owns one authenticated session: it starts it (auth, chat,
permission, pinned configuration, credentials, LLM/STT/TTS, MCP discovery),
serves ``refresh_token`` / ``stop`` once running, enforces the MCP tool policy
and runs Pipecat pipelines (see :mod:`onecx_pipecat.pipeline.builder`) over
the client's WebSocket.

Starting a session is the whole authentication story: the ``start_session``
message carries the user's OneCX tokens (never the URL), and every step fails
closed with a typed ``ErrorEvent``. Only tools resolved to ``ALWAYS_ALLOW`` are
exposed to the LLM.

A session outlives its WebSocket. Each pipeline is one *run* with freshly
built services; the principal, chat, pinned configuration, allowed tools and
the durable entry writer belong to the session. A disconnect ends the run,
terminalizes its open checkpoints and leaves the session ``DETACHED`` for the
resume grace period. ``resume_session`` (within that period, same user) starts
a new run whose context is replayed from the durable conversation entries in
sequence order; nothing of the abandoned run is revived. A permanently failed
STT service restarts the run in place the same way.

States: ``CREATED -> READY <-> DETACHED -> CLOSED``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from fastapi import WebSocket
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import OutputTransportMessageUrgentFrame
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameProcessor

from onecx_pipecat.adapters.agent_config import AgentConfigError
from onecx_pipecat.adapters.auth import AuthenticationError
from onecx_pipecat.adapters.chat import Chat, ChatAccessError
from onecx_pipecat.adapters.mcp import McpToolResult, propagated_headers
from onecx_pipecat.adapters.permission import allowed_tools
from onecx_pipecat.adapters.persistence import PersistenceError
from onecx_pipecat.container import AppContainer
from onecx_pipecat.models import (
    AgentConfigSnapshot,
    AgentToolSnapshot,
    Principal,
    StoredEntry,
    ToolProposal,
    VoiceEntry,
    VoiceEntryStatus,
)
from onecx_pipecat.pipeline.builder import (
    build_llm_context,
    build_voice_pipeline,
    set_system_prompt,
)
from onecx_pipecat.pipeline.entries import EntryWriter
from onecx_pipecat.pipeline.prompt import compose_system_prompt
from onecx_pipecat.pipeline.runner import DeferredCloseWebSocket, run_worker
from onecx_pipecat.pipeline.tools import build_tools_schema
from onecx_pipecat.protocol import (
    CapabilityRestored,
    Command,
    ContextUpdate,
    DegradedCapability,
    EndReason,
    ErrorEvent,
    Event,
    RefreshToken,
    ResumeSession,
    SessionClosed,
    SessionReady,
    StartSession,
    StopSession,
)
from onecx_pipecat.services.credentials import CredentialError
from onecx_pipecat.services.llm import LlmConfigError, build_llm
from onecx_pipecat.services.speech import (
    UnsupportedLanguageError,
    build_stt_service,
    build_tts_service,
    build_vad_analyzer,
)

if TYPE_CHECKING:
    from onecx_pipecat.registry import SessionRegistry

_NORMAL_CLOSURE = 1000
_POLICY_VIOLATION = 1008
logger = logging.getLogger(__name__)

_KEY_NAMESPACE = "voice"

# Session limits: reason -> (client-facing message, WebSocket close code). The
# client broke the audio size policy (1008); the other two are normal endings.
_LIMIT_OUTCOMES: dict[EndReason, tuple[str, int]] = {
    "session_max_duration": ("session reached its maximum duration", _NORMAL_CLOSURE),
    "session_idle_timeout": ("session was idle for too long", _NORMAL_CLOSURE),
    "audio_message_too_large": ("audio message exceeds the size limit", _POLICY_VIOLATION),
}


class SessionState(StrEnum):
    CREATED = "CREATED"
    READY = "READY"
    # The client disconnected; the session waits for a ``resume_session``.
    DETACHED = "DETACHED"
    CLOSED = "CLOSED"


class _RunServices:
    """The Pipecat services of one run; processors are never reused across pipelines."""

    def __init__(
        self, llm: FrameProcessor, stt: FrameProcessor, tts: FrameProcessor, tools: ToolsSchema
    ) -> None:
        self.llm, self.stt, self.tts, self.tools = llm, stt, tts, tools


class VoiceSession:
    """One focused voice session for one authenticated principal.

    The session's identity and tokens are established by the first
    ``start_session`` message, so the session is constructed before (and
    independently of) authentication.
    """

    def __init__(
        self,
        session_id: str,
        container: AppContainer,
        registry: SessionRegistry | None = None,
    ) -> None:
        self.session_id = session_id
        self.state = SessionState.CREATED
        self._container = container
        self._registry = registry
        self._principal: Principal | None = None
        self._apm_principal_token: str = ""
        self._authorization: str = ""
        self._snapshot: AgentConfigSnapshot | None = None
        self._chat: Chat | None = None
        self._allowed_tools: list[AgentToolSnapshot] = []
        self._start_failed = False
        self._services: _RunServices | None = None
        self._ai_context: list[str] = []
        self._llm_context: LLMContext | None = None
        self._history: list[dict[str, str]] = []
        self._writer: EntryWriter | None = None
        self._worker: PipelineWorker | None = None
        self._ended = False
        self._fatal_task: asyncio.Task[None] | None = None
        self._final_events: list[Event] = []
        self._close_code = _NORMAL_CLOSURE
        self._ready_at: float | None = None
        # Runs and their ends.
        self._run_no = 0
        self._attached = False
        self._run_finished = asyncio.Event()
        self._run_finished.set()
        self._disconnected = False
        self._preempted = False
        self._restart: str | None = None
        self._restart_task: asyncio.Task[None] | None = None
        self._stt_restarts = 0
        self._detached_at: float | None = None
        self._watcher: asyncio.Task[None] | None = None
        self._background: set[asyncio.Task[None]] = set()
        self._finishing: asyncio.Task[None] | None = None
        # Resumes run one at a time, and the watcher does not close a session mid-resume.
        self._resume_lock = asyncio.Lock()
        # MCP calls that failed during the current user turn (one continuation each).
        self._failed_tools: dict[tuple[str, str], McpToolResult] = {}

    # -- session identity -------------------------------------------------

    @property
    def principal(self) -> Principal | None:
        return self._principal

    @property
    def snapshot(self) -> AgentConfigSnapshot | None:
        return self._snapshot

    @property
    def allowed_tools(self) -> list[AgentToolSnapshot]:
        return list(self._allowed_tools)

    @property
    def apm_principal_token(self) -> str:
        return self._apm_principal_token

    @property
    def start_failed(self) -> bool:
        """True when the session was closed because ``start_session`` was rejected."""
        return self._start_failed

    @property
    def run_no(self) -> int:
        return self._run_no

    @property
    def writer(self) -> EntryWriter | None:
        return self._writer

    def _key_prefix(self) -> str:
        return f"{_KEY_NAMESPACE}:{self.session_id}:r{self._run_no}"

    def _own_prefix(self) -> str:
        return f"{_KEY_NAMESPACE}:{self.session_id}:"

    async def dispatch(self, command: Command) -> list[Event]:
        match command:
            case StartSession():
                return await self._start(
                    command.agent_id,
                    command.chat_id,
                    command.apm_principal_token,
                    command.authorization,
                    command.ai_context,
                    command.agent_config_version,
                )
            case ResumeSession():
                return [
                    ErrorEvent(code="illegal_state", message="resume_session opens a connection")
                ]
            case RefreshToken():
                return await self._refresh(command.apm_principal_token, command.authorization)
            case StopSession():
                return await self._stop()
            case ContextUpdate():
                return self._update_ai_context(command.ai_context)
        return [ErrorEvent(code="unknown_command", message="unsupported command")]

    def _update_ai_context(self, ai_context: list[str]) -> list[Event]:
        """Replace the page context; the LLM sees it from the next turn on."""
        if self.state is not SessionState.READY or self._snapshot is None:
            return [ErrorEvent(code="illegal_state", message="session is not active")]
        self._ai_context = list(ai_context)
        if self._llm_context is not None:
            set_system_prompt(self._llm_context, self._current_system_prompt())
        return []

    def _current_system_prompt(self) -> str:
        if self._snapshot is None:
            return ""
        return compose_system_prompt(self._snapshot, self._ai_context)

    # -- limits -----------------------------------------------------------

    def check_expiry(self) -> list[Event]:
        """End a READY session whose tokens have expired; no-op otherwise."""
        if self.state is not SessionState.READY:
            return []
        if not self._container.auth.is_expired(self._apm_principal_token):
            return []
        self.state = SessionState.CLOSED
        return [
            ErrorEvent(code="token_expired", message="session tokens expired without refresh"),
            SessionClosed(reason="token_expired"),
        ]

    def max_duration_exceeded(self, now: float | None = None) -> bool:
        """True when a running or detached session has outlived the maximum duration."""
        limit = self._container.settings.pipeline.max_session_duration_secs
        if (
            self.state not in (SessionState.READY, SessionState.DETACHED)
            or self._ready_at is None
            or limit <= 0
        ):
            return False
        return (time.monotonic() if now is None else now) - self._ready_at >= limit

    def resume_grace_exceeded(self, now: float | None = None) -> bool:
        if self.state is not SessionState.DETACHED or self._detached_at is None:
            return False
        grace = self._container.settings.voice.resume_grace_secs
        return (time.monotonic() if now is None else now) - self._detached_at >= grace

    def _begin_limit_end(self, reason: EndReason) -> tuple[list[Event], int] | None:
        """Close a READY session for ``reason``; None when it is not running anymore."""
        if self.state is not SessionState.READY or self._ended:
            return None
        message, close_code = _LIMIT_OUTCOMES[reason]
        self.state = SessionState.CLOSED
        return [ErrorEvent(code=reason, message=message), SessionClosed(reason=reason)], close_code

    async def end_for_limit(self, reason: EndReason) -> None:
        """End the session with a typed limit outcome; for callers outside the pipeline."""
        if outcome := self._begin_limit_end(reason):
            await self.end_pipeline(*outcome)

    def limit_exceeded(self, reason: EndReason) -> None:
        """End the session with a typed limit outcome from inside the pipeline.

        The worker cannot be cancelled from within itself, so, like
        :meth:`_fatal_context_failure`, the shutdown runs as a separate task.
        """
        if self._fatal_task is not None:
            return
        if outcome := self._begin_limit_end(reason):
            self._ended = True
            self._fatal_task = asyncio.create_task(self.end_pipeline(*outcome))

    def start_watcher(self) -> None:
        """Watch token expiry, the maximum duration and the resume grace period.

        It runs for the whole session, attached or not, so an idle or detached
        session still ends on time.
        """
        if self._watcher is None:
            self._watcher = asyncio.create_task(self._watch(), name=f"watch-{self.session_id}")

    async def _watch(self) -> None:
        interval = self._registry.check_interval if self._registry is not None else 5.0
        while self.state is not SessionState.CLOSED:
            await asyncio.sleep(interval)
            try:
                await self._check_limits()
            except Exception:  # noqa: BLE001 - the limits must stay enforced
                logger.exception(
                    "Voice session watcher check failed", extra={"session_id": self.session_id}
                )

    async def _check_limits(self) -> None:
        if self.state is SessionState.READY:
            if events := self.check_expiry():
                await self.end_pipeline(events, _POLICY_VIOLATION)
            elif self.max_duration_exceeded():
                await self.end_for_limit("session_max_duration")
        elif (
            self.state is SessionState.DETACHED
            and not self._resume_lock.locked()
            and (
                self._container.auth.is_expired(self._apm_principal_token)
                or self.max_duration_exceeded()
                or self.resume_grace_exceeded()
            )
        ):
            await self._close()

    # -- tools --------------------------------------------------------------

    def _new_user_turn(self) -> None:
        self._failed_tools.clear()

    async def invoke_tool(
        self, server_name: str, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> McpToolResult:
        """Invoke a tool, but only one the pinned configuration resolved to ALWAYS_ALLOW.

        A failed MCP call is not retried: it yields one structured degraded
        result (``unavailable``) and one ``degraded_capability`` event. Calling
        the same failed tool again in the same user turn returns that result
        again without another call or event.
        """
        if self.state is not SessionState.READY or self._snapshot is None:
            return McpToolResult(ok=False, error="session is not active")
        permitted = any(
            tool.server_name == server_name and tool.tool_name == tool_name
            for tool in self._allowed_tools
        )
        server = next((s for s in self._snapshot.mcp_servers if s.name == server_name), None)
        if not permitted or server is None:
            return McpToolResult(ok=False, error=f"tool {tool_name!r} is not permitted")
        failed = self._failed_tools.get((server_name, tool_name))
        if failed is not None:
            return failed
        proposal = ToolProposal(
            proposal_id=uuid4().hex,
            tool_name=tool_name,
            server_name=server_name,
            arguments=dict(arguments or {}),
        )
        result = await self._container.mcp.invoke(
            server, proposal, propagated_headers(self._apm_principal_token, self._authorization)
        )
        if result.ok:
            return result
        result = replace(result, unavailable=True)
        self._failed_tools[(server_name, tool_name)] = result
        logger.warning(
            "MCP tool call failed; continuing without it",
            extra={"session_id": self.session_id, "server": server_name, "tool": tool_name},
        )
        await self._emit(
            DegradedCapability(
                capability="mcp",
                server=server_name,
                tool=tool_name,
                reason=f"{server_name}/{tool_name}: {result.error}",
            )
        )
        return result

    # -- pipeline ---------------------------------------------------------

    async def _emit(self, event: Event) -> None:
        """Send an event through the attached run; dropped while detached."""
        if self._worker is not None:
            await self._worker.queue_frame(
                OutputTransportMessageUrgentFrame(message=event.model_dump())
            )

    async def run_pipeline(self, websocket: WebSocket) -> None:
        """Run the session over ``websocket`` until it ends or the client goes away.

        Each iteration is one run. An STT restart starts the next run on the
        same socket. On disconnect the session detaches and waits for a resume;
        on stop, token expiry, a limit or a fatal failure it closes: the final
        events are sent and the socket closed.
        """
        if self._services is None or self._writer is None:
            raise RuntimeError("session is not started")
        self._attached = True
        self._run_finished.clear()
        try:
            while not self._ended and not self._preempted:
                await self._run_once(websocket)
                if self._ended or self._disconnected or self._preempted:
                    break
                if self._restart != "stt":
                    break
                # The STT service gave up: same session, fresh run and services.
                await self._settle_run()
                await self._reload_history(fallback_to_context=True)
                if self._ended or self._preempted:
                    break  # a stop or a resume arrived between the runs
                if error := self._build_run_services():
                    logger.error("Could not rebuild speech recognition: %s", error)
                    break
                try:
                    for event in (
                        ErrorEvent(
                            code="stt_failed", message="speech recognition failed", retryable=True
                        ),
                        CapabilityRestored(capability="stt"),
                    ):
                        await websocket.send_json(event.model_dump())
                except Exception:  # noqa: BLE001 - the client may already be gone
                    self._disconnected = True
                    break
        except asyncio.CancelledError:
            # The connection handler is going away: the connection is lost. The
            # run is finished on its own task, so its writes still settle.
            self._attached = False
            self._disconnected = True
            self._finishing = asyncio.create_task(self._finish_run(websocket))
            raise
        except Exception:
            logger.exception("Voice session run failed")
            self._ended = True
        finally:
            self._attached = False
        await self._finish_run(websocket)

    async def _finish_run(self, websocket: WebSocket) -> None:
        try:
            await self._after_run(websocket)
        except Exception:
            logger.exception("Could not finish the voice session run")
        finally:
            self._run_finished.set()

    async def _run_once(self, websocket: WebSocket) -> None:
        services = self._services
        writer = self._writer
        assert services is not None and writer is not None
        self._run_no += 1
        self._disconnected = False
        self._restart = None
        self._failed_tools.clear()
        self._llm_context = build_llm_context(
            self._current_system_prompt(), self._history, services.tools
        )
        self._worker = build_voice_pipeline(
            websocket=DeferredCloseWebSocket(websocket),
            session_id=self.session_id,
            settings=self._container.settings,
            context=self._llm_context,
            llm=services.llm,
            stt=services.stt,
            tts=services.tts,
            writer=writer,
            key_prefix=self._key_prefix(),
            dispatch=self.dispatch,
            fatal_context_failure=self._fatal_context_failure,
            limit_exceeded=self.limit_exceeded,
            vad_analyzer=build_vad_analyzer(self._container.settings),
            on_disconnected=self._on_disconnected,
            on_stt_unusable=self._stt_unusable,
            on_user_turn_started=self._new_user_turn,
        )
        writer.emit = self._emit
        logger.info(
            "Voice session run started",
            extra={"session_id": self.session_id, "run": self._run_no},
        )
        try:
            await run_worker(self._worker)
        finally:
            writer.emit = None
            for task in (self._fatal_task, self._restart_task):
                if task is None:
                    continue
                try:
                    await task
                except Exception:
                    logger.exception("Session shutdown task failed")
            self._fatal_task = None
            self._restart_task = None
            self._worker = None

    def _on_disconnected(self) -> None:
        self._disconnected = True

    def _stt_unusable(self) -> bool:
        """Restart the run with a fresh STT service, at most ``speech.stt_max_restarts`` times.

        True when the restart was scheduled; the session then reports the failure.
        """
        if self._ended or self._worker is None:
            return False
        if self._restart is not None:
            return True
        if self._stt_restarts >= self._container.settings.speech.stt_max_restarts:
            logger.error("Speech recognition stays unavailable; restart limit reached")
            return False
        self._stt_restarts += 1
        self._restart = "stt"
        logger.warning(
            "Speech recognition unusable; restarting the run",
            extra={"session_id": self.session_id, "restart": self._stt_restarts},
        )
        self._restart_task = asyncio.create_task(self._worker.cancel(reason="stt_restart"))
        return True

    async def _settle_run(self) -> None:
        """After a run: let queued writes land, then terminalize its open checkpoints."""
        if self._writer is not None:
            await _settle(self._writer, self._container.settings.persistence.drain_timeout_secs)

    async def _after_run(self, websocket: WebSocket) -> None:
        await self._settle_run()
        resumable = (
            not self._ended
            and (self._disconnected or self._preempted)
            and self._container.settings.voice.resume_grace_secs > 0
        )
        if self._preempted and not self._ended and self.state is not SessionState.CLOSED:
            # A resume took the session over; the old socket just goes away.
            # A run that also ended for good (stop, a limit, a fatal failure)
            # closes below instead, and the waiting resume finds no session.
            self.state = SessionState.DETACHED
            self._detached_at = time.monotonic()
            await _close_quietly(websocket, _NORMAL_CLOSURE)
            return
        if resumable:
            self.state = SessionState.DETACHED
            self._detached_at = time.monotonic()
            logger.info("Voice session detached", extra={"session_id": self.session_id})
            await _close_quietly(websocket, _NORMAL_CLOSURE)
            return
        await self._close(settled=True)
        try:
            for event in self._final_events or [SessionClosed(reason="pipeline_ended")]:
                await websocket.send_json(event.model_dump())
            await websocket.close(code=self._close_code)
        except Exception:  # noqa: BLE001 - the client may already be gone
            pass

    async def end_pipeline(self, events: list[Event], close_code: int) -> None:
        """Stop the pipeline; ``events`` are sent after it, then the socket closes."""
        self._final_events = events
        self._close_code = close_code
        self._ended = True
        if self._worker is not None:
            await self._worker.cancel(reason="session_ended")
        elif not self._attached:
            await self._close()

    async def _fatal_context_failure(self, _failure: Exception) -> None:
        """Close rather than continue when interrupted context cannot be reconciled."""
        if self._ended or self._fatal_task is not None:
            return
        events: list[Event] = [
            ErrorEvent(code="llm_failed", message="language model context could not be reconciled"),
            SessionClosed(reason="context_inconsistent"),
        ]
        self.state = SessionState.CLOSED
        self._ended = True
        self._fatal_task = asyncio.create_task(self.end_pipeline(events, _NORMAL_CLOSURE))

    async def _persistence_inconsistent(self, _failure: PersistenceError) -> None:
        """A write was rejected for good: the history could diverge, so the session ends."""
        if self._ended:
            return
        self.state = SessionState.CLOSED
        self._ended = True
        events: list[Event] = [SessionClosed(reason="persistence_inconsistent")]
        if self._worker is not None and self._fatal_task is None:
            self._fatal_task = asyncio.create_task(self.end_pipeline(events, _NORMAL_CLOSURE))
        elif not self._attached:
            self._final_events = events
            self._spawn(self._close())

    def detach(self) -> None:
        """A resumed connection was lost before its run started: wait for the next resume."""
        if self.state is SessionState.READY and not self._attached and not self._ended:
            self.state = SessionState.DETACHED
            self._detached_at = time.monotonic()

    async def release(self) -> None:
        """End the session for good if no run owns it; idempotent.

        Used when the connection is lost before a run started. A running or
        detached session ends through its run or its watcher instead.
        """
        if self._attached or self.state is SessionState.DETACHED:
            return
        self._ended = True
        if self._worker is not None:
            await self._worker.cancel(reason="released")
        await self._close()

    async def _close(self, *, settled: bool = False) -> None:
        """Close for good: settle the writes, drop the session from the registry.

        ``settled``: the run's writes were just settled, so they are not waited for again.
        """
        if self.state is SessionState.CLOSED and self._writer is None:
            return
        self.state = SessionState.CLOSED
        self._ended = True
        writer, self._writer = self._writer, None
        try:
            if writer is not None:
                try:
                    if not settled:
                        await _settle(
                            writer, self._container.settings.persistence.drain_timeout_secs
                        )
                finally:
                    await writer.close()
        finally:
            # Always let go of the session, even if settling the writes failed.
            if self._registry is not None:
                self._registry.remove(self)
            for task in list(self._background):
                task.cancel()
            watcher, self._watcher = self._watcher, None
            if watcher is not None and watcher is not asyncio.current_task():
                watcher.cancel()

    def _spawn(self, coroutine) -> None:
        """Run best-effort background work; its failures are logged, never raised."""
        task = asyncio.create_task(coroutine)
        self._background.add(task)

        def finished(done: asyncio.Task[None]) -> None:
            self._background.discard(done)
            if not done.cancelled() and (failure := done.exception()) is not None:
                logger.error(
                    "Voice session background task failed",
                    exc_info=(type(failure), failure, failure.__traceback__),
                )

        task.add_done_callback(finished)

    # -- persistence --------------------------------------------------------

    async def _put_entry(self, entry: VoiceEntry) -> None:
        """Write to the anchored chat with the current (refreshable) user token."""
        if self._chat is None or self._principal is None or self._snapshot is None:
            raise PersistenceError("session has no chat or pinned configuration")
        entry = entry.model_copy(
            update={"agent_config_version": self._snapshot.agent_config_version}
        )
        await self._container.persistence.put_entry(
            self._chat.chat_id,
            entry,
            apm_principal_token=self._apm_principal_token,
            user_id=self._principal.subject,
        )
        logger.info(
            "Voice conversation entry saved",
            extra={
                "session_id": self.session_id,
                "agent_id": self._snapshot.agent_id,
                "agent_config_version": self._snapshot.agent_config_version,
                "entry_id": entry.idempotency_key,
                "entry_kind": entry.kind.value,
                "entry_status": entry.status.value,
            },
        )

    async def _save_entry(self, entry: VoiceEntry) -> str:
        """Write one entry directly; returns its key."""
        await self._put_entry(entry)
        return entry.idempotency_key

    async def _reload_history(self, *, fallback_to_context: bool = False) -> None:
        """Rebuild the next run's context from the durable entries, in sequence order."""
        assert self._chat is not None
        try:
            self._history = await self._container.persistence.replay(
                self._chat.chat_id,
                apm_principal_token=self._apm_principal_token,
                limit=self._container.settings.chat.history_max_messages,
            )
        except PersistenceError:
            if not fallback_to_context or self._llm_context is None:
                raise
            logger.warning("Replay unavailable; the restarted run keeps the current context")
            self._history = [
                message
                for message in self._llm_context.get_messages()[1:]
                if isinstance(message, dict) and message.get("role") in ("user", "assistant")
            ]

    async def _reconcile_own_entries(self) -> None:
        """Terminalize every open checkpoint of an earlier run of this session."""
        assert self._chat is not None and self._writer is not None
        self._writer.reconcile_open()
        stored = await self._container.persistence.open_entries(
            self._chat.chat_id, apm_principal_token=self._apm_principal_token
        )
        for entry in stored:
            if entry.idempotency_key.startswith(self._own_prefix()) and not (
                self._writer.has_pending(entry.idempotency_key)
            ):
                self._writer.submit(_interrupted(entry), reconcile=True)

    async def _reconcile_abandoned_entries(self) -> None:
        """Best effort: terminalize voice checkpoints older than any live session can be.

        chat-svc filters by age on its own clock. Failures are logged and never
        affect this session.
        """
        settings = self._container.settings
        max_duration = settings.pipeline.max_session_duration_secs
        if max_duration <= 0 or self._chat is None:
            return
        chat_id, token = self._chat.chat_id, self._apm_principal_token
        try:
            stale = await self._container.persistence.open_entries(
                chat_id,
                apm_principal_token=token,
                older_than_secs=max_duration + settings.voice.resume_grace_secs,
            )
        except PersistenceError as exc:
            logger.warning("Could not list abandoned voice checkpoints: %s", exc)
            return
        for entry in stale:
            key = entry.idempotency_key
            if not key.startswith(f"{_KEY_NAMESPACE}:") or key.startswith(self._own_prefix()):
                continue
            try:
                # The stored type and configuration version are echoed: they never change.
                await self._container.persistence.put_entry(
                    chat_id, _interrupted(entry), apm_principal_token=token
                )
                logger.info("Abandoned voice checkpoint interrupted", extra={"entry_id": key})
            except PersistenceError as exc:
                if not exc.already_terminal:
                    logger.warning("Could not interrupt abandoned checkpoint %s: %s", key, exc)

    # -- start / resume / refresh / stop ----------------------------------

    def _reset(self) -> None:
        """Drop everything a half-finished start may have established."""
        self._principal = None
        self._apm_principal_token = ""
        self._authorization = ""
        self._snapshot = None
        self._chat = None
        self._history = []
        self._ai_context = []
        self._llm_context = None
        self._allowed_tools = []
        self._services = None
        self._writer = None

    def _fail_start(self, code: str, message: str) -> list[Event]:
        self._reset()
        self.state = SessionState.CLOSED
        self._start_failed = True
        return [ErrorEvent(code=code, message=message), SessionClosed(reason="start_failed")]

    def _build_processors(
        self,
    ) -> tuple[FrameProcessor, FrameProcessor, FrameProcessor] | tuple[str, str]:
        """LLM, STT and TTS for the pinned provider and language; or an error code and message."""
        assert self._snapshot is not None
        settings = self._container.settings
        try:
            llm = build_llm(self._snapshot, settings, self._container.credentials)
            stt = build_stt_service(settings, self._snapshot.language_code)
            tts = build_tts_service(settings, self._snapshot.language_code)
        except (CredentialError, LlmConfigError) as exc:
            return "config_unavailable", str(exc)
        except UnsupportedLanguageError as exc:
            return "unsupported_language", str(exc)
        return llm, stt, tts

    def _use_processors(
        self, llm: FrameProcessor, stt: FrameProcessor, tts: FrameProcessor
    ) -> None:
        assert self._snapshot is not None
        tools = build_tools_schema(llm, self, self._snapshot, self._allowed_tools)
        self._services = _RunServices(llm, stt, tts, tools)

    def _build_run_services(self) -> tuple[str, str] | None:
        """Fresh services and tool handlers for the next run; an error code otherwise."""
        built = self._build_processors()
        if isinstance(built[0], str):
            return built  # type: ignore[return-value]
        self._use_processors(*built)  # type: ignore[arg-type]
        return None

    async def _start(
        self,
        agent_id: str,
        chat_id: str,
        apm_principal_token: str,
        authorization: str,
        ai_context: list[str],
        agent_config_version: str | None = None,
    ) -> list[Event]:
        if self.state is not SessionState.CREATED:
            return [ErrorEvent(code="illegal_state", message="session already started")]
        self._ai_context = list(ai_context)

        # 1. Authenticate the token carried by the message (never the URL).
        try:
            principal = await self._container.auth.authenticate(apm_principal_token)
        except AuthenticationError as exc:
            return self._fail_start("authentication_failed", str(exc))
        self._principal = principal
        self._apm_principal_token = apm_principal_token
        self._authorization = authorization

        # 2. Load the chat; fail closed if missing/inaccessible or not the user's.
        try:
            chat = await self._container.chat.load(chat_id, apm_principal_token)
        except ChatAccessError as exc:
            return self._fail_start("chat_not_accessible", str(exc))
        if principal.subject not in chat.user_ids:
            return self._fail_start("chat_not_accessible", f"chat {chat_id!r} not accessible")
        self._chat = chat

        # 2b. Load the chat history to seed the LLM context; fail closed on error.
        try:
            self._history = await self._container.persistence.history(
                chat_id,
                apm_principal_token=apm_principal_token,
                limit=self._container.settings.chat.history_max_messages,
            )
        except PersistenceError as exc:
            return self._fail_start("chat_not_accessible", f"chat history unavailable: {exc}")

        # 3. Check the user's existing OneCX voice permission.
        if not await self._container.permission.has_voice_permission(
            principal, apm_principal_token, authorization
        ):
            return self._fail_start("voice_not_permitted", "user lacks the voice permission")

        # 4. Pin the agent configuration for the whole session.
        try:
            snapshot = await self._container.agent_config.pin(
                principal.tenant_id, agent_id, apm_principal_token, agent_config_version
            )
            if (
                not snapshot.agent_config_version.strip()
                or snapshot.agent_id != agent_id
                or (
                    agent_config_version is not None
                    and snapshot.agent_config_version != agent_config_version
                )
            ):
                raise AgentConfigError("configuration version is missing or does not match")
        except AgentConfigError as exc:
            return self._fail_start("config_unavailable", str(exc))
        self._snapshot = snapshot

        # 5. Build the LLM and speech services for the pinned provider and language.
        settings = self._container.settings
        built = self._build_processors()
        if isinstance(built[0], str):
            return self._fail_start(*built)  # type: ignore[arg-type]

        # 6. Discover tools once on the agent's own MCP servers, forwarding the user's tokens.
        discovery = await self._container.mcp.discover(
            snapshot.mcp_servers, propagated_headers(apm_principal_token, authorization)
        )

        # 7. Expose only tools the pinned configuration resolves to ALWAYS_ALLOW.
        self._allowed_tools = allowed_tools(snapshot, discovery.tools)
        self._use_processors(*built)  # type: ignore[arg-type]

        self._writer = EntryWriter(
            self._put_entry,
            retry_initial_secs=settings.persistence.retry_initial_secs,
            retry_max_secs=settings.persistence.retry_max_secs,
            on_fatal=self._persistence_inconsistent,
        )
        self.state = SessionState.READY
        self._ready_at = time.monotonic()
        if self._registry is not None:
            self._registry.add(self)
        self._spawn(self._reconcile_abandoned_entries())
        events: list[Event] = [
            SessionReady(
                session_id=self.session_id,
                agent_id=snapshot.agent_id,
                schema_version=snapshot.schema_version,
                agent_config_version=snapshot.agent_config_version,
            )
        ]
        logger.info(
            "Voice session ready",
            extra={
                "session_id": self.session_id,
                "agent_id": snapshot.agent_id,
                "agent_config_version": snapshot.agent_config_version,
            },
        )
        # 8. Report each skipped MCP server; the session continues degraded.
        for server_name, reason in discovery.degraded:
            events.append(
                DegradedCapability(
                    reason=f"{server_name}: {reason}", capability="mcp", server=server_name
                )
            )
        return events

    async def resume(self, command: ResumeSession) -> list[Event]:
        """Re-attach a new connection, one resume at a time; see :meth:`_resume`."""
        async with self._resume_lock:
            return await self._resume(command)

    async def _resume(self, command: ResumeSession) -> list[Event]:
        """Re-attach a new connection; the caller runs :meth:`run_pipeline` when READY.

        The new tokens must belong to the session's user, who must still have
        access to the chat and the voice permission. A run that is still
        attached (a half-open socket) is ended first. Then the queued writes
        must land, the open checkpoints of earlier runs are interrupted and the
        context is replayed from the durable entries in sequence order.
        """
        if self.state not in (SessionState.READY, SessionState.DETACHED) or self._ended:
            return [ErrorEvent(code="session_not_found", message="no resumable voice session")]
        try:
            principal = await self._container.auth.authenticate(command.apm_principal_token)
        except AuthenticationError as exc:
            return [ErrorEvent(code="authentication_failed", message=str(exc))]
        current = self._principal
        if (
            current is None
            or principal.subject != current.subject
            or principal.tenant_id != current.tenant_id
        ):
            return [
                ErrorEvent(code="principal_mismatch", message="token belongs to a different user")
            ]
        assert self._chat is not None
        try:
            chat = await self._container.chat.load(self._chat.chat_id, command.apm_principal_token)
        except ChatAccessError as exc:
            return [ErrorEvent(code="chat_not_accessible", message=str(exc))]
        if principal.subject not in chat.user_ids:
            return [ErrorEvent(code="chat_not_accessible", message="chat not accessible")]
        if not await self._container.permission.has_voice_permission(
            principal, command.apm_principal_token, command.authorization
        ):
            return [
                ErrorEvent(code="voice_not_permitted", message="user lacks the voice permission")
            ]

        # One connection at a time: end a run that is still attached.
        if self._attached:
            self._preempted = True
            if self._worker is not None:
                await self._worker.cancel(reason="resumed")
        await self._run_finished.wait()
        self._preempted = False
        if self.state is not SessionState.DETACHED or self._ended or self._writer is None:
            return [ErrorEvent(code="session_not_found", message="no resumable voice session")]

        self._principal = principal
        self._apm_principal_token = command.apm_principal_token
        self._authorization = command.authorization
        timeout = self._container.settings.persistence.drain_timeout_secs
        try:
            if not await self._writer.drain(timeout):
                raise PersistenceError(
                    "queued conversation entries are not saved yet", retryable=True
                )
            await self._reconcile_own_entries()
            if not await self._writer.drain(timeout):
                raise PersistenceError("open checkpoints could not be interrupted", retryable=True)
            await self._reload_history()
        except PersistenceError as exc:
            return [
                ErrorEvent(
                    code="persistence_failed",
                    message=f"conversation could not be restored: {exc}",
                    retryable=exc.retryable,
                )
            ]
        if error := self._build_run_services():
            return [ErrorEvent(code=error[0], message=error[1])]
        self.state = SessionState.READY
        self._detached_at = None
        self._spawn(self._reconcile_abandoned_entries())
        assert self._snapshot is not None
        logger.info(
            "Voice session resumed",
            extra={"session_id": self.session_id, "replayed": len(self._history)},
        )
        return [
            SessionReady(
                session_id=self.session_id,
                agent_id=self._snapshot.agent_id,
                schema_version=self._snapshot.schema_version,
                agent_config_version=self._snapshot.agent_config_version,
                resumed=True,
            )
        ]

    async def _refresh(self, apm_principal_token: str, authorization: str) -> list[Event]:
        """Replace the session tokens; fail closed if the new token is invalid."""
        if self.state is not SessionState.READY:
            return [ErrorEvent(code="illegal_state", message="session is not active")]
        try:
            principal = await self._container.auth.refresh(apm_principal_token)
        except AuthenticationError as exc:
            return [ErrorEvent(code="authentication_failed", message=str(exc))]
        # A refresh extends the same user's session; it must never switch the user,
        # whose chat access and voice permission were checked only at start.
        current = self._principal
        if (
            current is None
            or principal.subject != current.subject
            or principal.tenant_id != current.tenant_id
        ):
            return [
                ErrorEvent(
                    code="principal_mismatch",
                    message="refreshed token belongs to a different user",
                )
            ]
        self._principal = principal
        self._apm_principal_token = apm_principal_token
        self._authorization = authorization
        return []

    async def _stop(self) -> list[Event]:
        events: list[Event] = [SessionClosed(reason="client_stopped")]
        self.state = SessionState.CLOSED
        self._final_events = events
        self._close_code = _NORMAL_CLOSURE
        self._ended = True
        return events


def _interrupted(entry: StoredEntry) -> VoiceEntry:
    return VoiceEntry(
        kind=entry.kind,
        text=entry.text,
        idempotency_key=entry.idempotency_key,
        status=VoiceEntryStatus.INTERRUPTED,
        agent_config_version=entry.agent_config_version,
    )


async def _settle(writer: EntryWriter, timeout: float) -> bool:
    """Let queued writes land, then interrupt the open checkpoints; False if not all landed.

    While writes are failing this waits once, then queues the interruptions behind them.
    """
    landed = await writer.drain(timeout)
    writer.reconcile_open()
    return landed and await writer.drain(timeout)


async def _close_quietly(websocket: WebSocket, code: int) -> None:
    try:
        await websocket.close(code=code)
    except Exception:  # noqa: BLE001 - the client may already be gone
        pass
