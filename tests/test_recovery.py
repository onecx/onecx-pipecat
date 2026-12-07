"""Deterministic recovery: disconnect, resume, stale runs, and partial dependency failure."""

from __future__ import annotations

import copy
import json
import time

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import InputAudioRawFrame, LLMContextFrame

from onecx_pipecat import session as session_module
from onecx_pipecat.adapters.mcp import McpToolResult
from onecx_pipecat.app import create_app
from onecx_pipecat.models import (
    McpServerSnapshot,
    PermissionAction,
    VoiceEntry,
    VoiceEntryKind,
    VoiceEntryStatus,
)
from onecx_pipecat.pipeline.tools import degraded_tool_result
from onecx_pipecat.protocol import StartSession
from onecx_pipecat.services.inmemory import InMemoryLLM, InMemorySTT
from onecx_pipecat.session import SessionState, VoiceSession
from tests.fakes import FakePersistence, fake_container
from tests.voice_helpers import (
    GatedTTS,
    _receive_json_bounded,
    _speak,
    _until,
    disconnect_and_drain,
    end_session,
    wait_for_close,
)

TRANSCRIPT = "in-memory transcript"
COMPLETED, INTERRUPTED, OPEN = (
    VoiceEntryStatus.COMPLETED,
    VoiceEntryStatus.INTERRUPTED,
    VoiceEntryStatus.IN_PROGRESS,
)


def _start_message(token: str = "t-1") -> dict:
    return {
        "type": "start_session",
        "agent_id": "onecx-agent",
        "chat_id": "chat-1",
        "apm_principal_token": token,
    }


def _resume_message(session_id: str, token: str = "t-1") -> dict:
    return {"type": "resume_session", "session_id": session_id, "apm_principal_token": token}


def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.01)


def _assert_quiet(ws, seconds: float = 0.3) -> None:
    """No event arrives for ``seconds``."""
    try:
        event = _receive_json_bounded(ws, timeout=seconds)
    except TimeoutError:
        return
    raise AssertionError(f"unexpected event {event}")


class _RecordingLLM(InMemoryLLM):
    def __init__(self, contexts: list, reply: str | None = None) -> None:
        super().__init__(reply=reply)
        self._contexts = contexts

    async def process_frame(self, frame, direction):
        if isinstance(frame, LLMContextFrame):
            self._contexts.append(copy.deepcopy(frame.context.get_messages()))
        await super().process_frame(frame, direction)


@pytest.fixture
def recovery(monkeypatch):
    """A container whose session survives a disconnect; LLM contexts are recorded."""
    container = fake_container(token="t-1")
    container.settings.voice.resume_grace_secs = 30
    persistence = FakePersistence()
    container.persistence = persistence  # type: ignore[assignment]
    contexts: list = []
    reply = {"text": None}
    monkeypatch.setattr(
        session_module, "build_llm", lambda *args: _RecordingLLM(contexts, reply["text"])
    )
    return container, persistence, contexts, reply


def _slow_tts(monkeypatch) -> None:
    monkeypatch.setattr(
        session_module,
        "build_tts_service",
        lambda settings, language: GatedTTS(
            sample_rate=settings.speech.sample_rate_hz, audio_seconds=2
        ),
    )


def _start(ws) -> str:
    ws.send_json(_start_message())
    ready = _receive_json_bounded(ws)
    assert ready["kind"] == "session_ready" and ready["resumed"] is False
    return ready["session_id"]


def _disconnect(ws) -> None:
    """Drop the connection and wait until the server let go of it."""
    disconnect_and_drain(ws)


# -- disconnect and resume ----------------------------------------------------


def test_disconnect_interrupts_the_reply_and_resume_replays_durable_entries(monkeypatch, recovery):
    container, persistence, contexts, reply = recovery
    reply["text"] = "First sentence. Second sentence."
    _slow_tts(monkeypatch)
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _speak(ws)
            _until(ws, "assistant_text")
            _disconnect(ws)
        session = container.sessions.get(session_id)
        assert session is not None
        _wait_until(lambda: session.state is SessionState.DETACHED)

        # The run ended: its reply holds only the captions delivered before the drop.
        [human, assistant] = persistence.entries
        assert (human.kind, human.status, human.text) == (
            VoiceEntryKind.HUMAN,
            COMPLETED,
            TRANSCRIPT,
        )
        assert (assistant.kind, assistant.status) == (VoiceEntryKind.ASSISTANT, INTERRUPTED)
        assert assistant.text in ("First sentence.", "First sentence. Second sentence.")
        assert human.idempotency_key == f"voice:{session_id}:r1:u1"
        assert assistant.idempotency_key == f"voice:{session_id}:r1:a1"

        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json(_resume_message(session_id))
            ready = _receive_json_bounded(ws)
            assert ready["kind"] == "session_ready"
            assert (ready["session_id"], ready["resumed"]) == (session_id, True)
            assert session.run_no == 2
            # Nothing of the abandoned run is revived: no inference until the user speaks.
            _assert_quiet(ws)
            assert len(contexts) == 1
            _speak(ws)
            _until(ws, "turn_complete")
            end_session(ws)

    replayed = [
        {"role": "user", "content": TRANSCRIPT},
        {"role": "assistant", "content": assistant.text},
    ]
    assert contexts[-1][1:] == [*replayed, {"role": "user", "content": TRANSCRIPT}]
    assert [(e.idempotency_key, e.status) for e in persistence.entries][2:] == [
        (f"voice:{session_id}:r2:u1", COMPLETED),
        (f"voice:{session_id}:r2:a1", COMPLETED),
    ]
    assert session.state is SessionState.CLOSED
    assert session_id not in container.sessions


def test_resume_does_not_run_inference_for_a_trailing_human_entry(monkeypatch, recovery):
    container, persistence, contexts, _ = recovery
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _disconnect(ws)
        session = container.sessions.get(session_id)
        _wait_until(lambda: session.state is SessionState.DETACHED)
        # A human entry whose reply never happened (the run was lost before it).
        persistence_entry = VoiceEntry(
            kind=VoiceEntryKind.HUMAN, text="unanswered", idempotency_key="voice:x:r1:u1"
        )
        client.portal.call(persistence.put_entry, "chat-1", persistence_entry)
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json(_resume_message(session_id))
            assert _receive_json_bounded(ws)["resumed"] is True
            _assert_quiet(ws)
            end_session(ws)
    assert contexts == []


@pytest.mark.parametrize(
    ("session_id", "token", "code"),
    [
        ("missing", "t-1", "session_not_found"),
        (None, "t-2", "principal_mismatch"),
        (None, "bogus", "authentication_failed"),
    ],
)
def test_a_rejected_resume_closes_the_connection_and_keeps_the_session(
    recovery, session_id, token, code
):
    container, _, _, _ = recovery
    container.auth.seed("t-2", subject="user-2", tenant_id="local")
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            real_id = _start(ws)
            _disconnect(ws)
        session = container.sessions.get(real_id)
        _wait_until(lambda: session.state is SessionState.DETACHED)
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json(_resume_message(session_id or real_id, token))
            error = _receive_json_bounded(ws)
            assert (error["kind"], error["code"], error["retryable"]) == ("error", code, False)
            assert wait_for_close(ws)["code"] == 1008
        assert session.state is SessionState.DETACHED


def test_a_resume_while_persistence_is_down_is_retryable(recovery):
    container, persistence, _, _ = recovery
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _disconnect(ws)
        session = container.sessions.get(session_id)
        _wait_until(lambda: session.state is SessionState.DETACHED)
        persistence.fail_replay = True
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json(_resume_message(session_id))
            error = _receive_json_bounded(ws)
            assert (error["code"], error["retryable"]) == ("persistence_failed", True)
            assert wait_for_close(ws)["code"] == 1013
        assert session.state is SessionState.DETACHED
        persistence.fail_replay = False
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json(_resume_message(session_id))
            assert _receive_json_bounded(ws)["resumed"] is True
            end_session(ws)


def test_a_resume_takes_over_a_connection_that_is_still_attached(recovery):
    container, _, _, _ = recovery
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as old:
            session_id = _start(old)
            with client.websocket_connect("/ws/voice") as new:
                new.send_json(_resume_message(session_id))
                ready = _receive_json_bounded(new)
                assert ready["resumed"] is True
                assert wait_for_close(old)["code"] == 1000
                session = container.sessions.get(session_id)
                assert session.run_no == 2
                _speak(new)
                _until(new, "turn_complete")
                end_session(new)


class _SlowReplayPersistence(FakePersistence):
    async def replay(self, chat_id, *, apm_principal_token="", limit=50):
        await session_module.asyncio.sleep(0.1)
        return await super().replay(chat_id, apm_principal_token=apm_principal_token, limit=limit)


def test_concurrent_resumes_leave_exactly_one_connection_attached(recovery):
    container, _, _, _ = recovery
    container.persistence = _SlowReplayPersistence()  # type: ignore[assignment]
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _disconnect(ws)
        session = container.sessions.get(session_id)
        _wait_until(lambda: session.state is SessionState.DETACHED)
        with (
            client.websocket_connect("/ws/voice") as first,
            client.websocket_connect("/ws/voice") as second,
        ):
            first.send_json(_resume_message(session_id))
            second.send_json(_resume_message(session_id))
            replies = {
                "first": _receive_json_bounded(first),
                "second": _receive_json_bounded(second),
            }
            sockets = {"first": first, "second": second}
            ready = [name for name, reply in replies.items() if reply["kind"] == "session_ready"]
            assert ready, replies
            if len(ready) == 2:
                # The later resume took over: the earlier connection was closed.
                closed = [name for name in ready if wait_for_close(sockets[name])["code"] == 1000]
                assert len(closed) == 1
                survivor = next(name for name in ready if name not in closed)
            else:
                [survivor] = ready
                loser = "second" if survivor == "first" else "first"
                assert replies[loser]["code"] == "session_not_found"
            _speak(sockets[survivor])
            _until(sockets[survivor], "turn_complete")
            end_session(sockets[survivor])


def test_a_detached_session_closes_after_the_grace_period(recovery):
    container, _, _, _ = recovery
    container.settings.voice.resume_grace_secs = 0.05
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _disconnect(ws)
        _wait_until(lambda: session_id not in container.sessions)
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json(_resume_message(session_id))
            assert _receive_json_bounded(ws)["code"] == "session_not_found"


def test_without_a_grace_period_a_disconnect_closes_the_session(recovery):
    container, _, _, _ = recovery
    container.settings.voice.resume_grace_secs = 0
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _disconnect(ws)
        _wait_until(lambda: session_id not in container.sessions)


def test_a_detached_session_ends_when_its_token_expires(recovery):
    container, _, _, _ = recovery
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _disconnect(ws)
        session = container.sessions.get(session_id)
        _wait_until(lambda: session.state is SessionState.DETACHED)
        container.auth.mark_expired("t-1")
        _wait_until(lambda: session_id not in container.sessions)
        assert session.state is SessionState.CLOSED


def test_stop_closes_the_session_for_good(recovery):
    container, _, _, _ = recovery
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            end_session(ws)
        _wait_until(lambda: session_id not in container.sessions)


# -- stale runs ---------------------------------------------------------------


def test_resume_interrupts_open_checkpoints_of_earlier_runs(recovery):
    container, persistence, _, _ = recovery
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _disconnect(ws)
        session = container.sessions.get(session_id)
        _wait_until(lambda: session.state is SessionState.DETACHED)
        # An open checkpoint of this session that the writer never saw land.
        stale = VoiceEntry(
            kind=VoiceEntryKind.ASSISTANT,
            text="Half a reply",
            idempotency_key=f"voice:{session_id}:r1:a7",
            status=OPEN,
        )
        client.portal.call(persistence.put_entry, "chat-1", stale)
        with client.websocket_connect("/ws/voice") as ws:
            ws.send_json(_resume_message(session_id))
            assert _receive_json_bounded(ws)["resumed"] is True
            end_session(ws)
    [entry] = [e for e in persistence.entries if e.idempotency_key == stale.idempotency_key]
    assert (entry.status, entry.text) == (INTERRUPTED, "Half a reply")


async def test_start_interrupts_only_abandoned_voice_checkpoints_of_other_sessions():
    container = fake_container(token="t-1")
    container.settings.pipeline.max_session_duration_secs = 0.05
    container.settings.voice.resume_grace_secs = 0
    persistence = container.persistence

    def checkpoint(key: str, version: str = "") -> VoiceEntry:
        return VoiceEntry(
            kind=VoiceEntryKind.ASSISTANT,
            text=f"text of {key}",
            idempotency_key=key,
            status=OPEN,
            agent_config_version=version,
        )

    await persistence.put_entry("chat-1", checkpoint("voice:gone:r1:a1", "old-version"))
    await persistence.put_entry("chat-1", checkpoint("typed:r1:a1"))
    time.sleep(0.1)
    await persistence.put_entry("chat-1", checkpoint("voice:live:r1:a1"))

    session = VoiceSession("s-new", container, container.sessions)
    await session.dispatch(
        StartSession(agent_id="onecx-agent", chat_id="chat-1", apm_principal_token="t-1")
    )
    for _ in range(50):
        if persistence.entries_of("chat-1")[0].status is INTERRUPTED:
            break
        await session_module.asyncio.sleep(0.01)
    status = {e.idempotency_key: (e.status, e.agent_config_version) for e in persistence.entries}
    # Old enough to be dead: interrupted, keeping its own configuration version.
    assert status["voice:gone:r1:a1"] == (INTERRUPTED, "old-version")
    # Possibly live, or not a voice entry: untouched.
    assert status["voice:live:r1:a1"][0] is OPEN
    assert status["typed:r1:a1"][0] is OPEN
    await session.release()


async def test_stale_reconciliation_is_skipped_without_a_maximum_duration():
    container = fake_container(token="t-1")
    container.settings.pipeline.max_session_duration_secs = 0
    await container.persistence.put_entry(
        "chat-1",
        VoiceEntry(
            kind=VoiceEntryKind.ASSISTANT, text="x", idempotency_key="voice:gone:r1:a1", status=OPEN
        ),
    )
    session = VoiceSession("s-new", container, container.sessions)
    await session.dispatch(
        StartSession(agent_id="onecx-agent", chat_id="chat-1", apm_principal_token="t-1")
    )
    await session_module.asyncio.sleep(0.05)
    assert container.persistence.entries[0].status is OPEN
    await session.release()


# -- partial dependency failure -------------------------------------------------


def test_a_persistence_failure_takes_no_new_turns_until_it_is_restored(recovery):
    container, persistence, contexts, _ = recovery
    persistence.fail_human = True
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            _start(ws)
            _speak(ws)
            error = _until(ws, "error")[-1]
            assert (error["code"], error["retryable"]) == ("persistence_failed", True)
            # Drain the in-flight reply's events, then a new turn is refused.
            while True:
                try:
                    _receive_json_bounded(ws, timeout=0.5)
                except TimeoutError:
                    break
            _speak(ws)
            _assert_quiet(ws)
            assert len(contexts) == 1
            persistence.fail_human = False
            seen = {event["kind"] for event in _until(ws, "capability_restored")}
            assert "error" not in seen
            _speak(ws)
            _until(ws, "turn_complete")
            end_session(ws)
    assert [(e.kind, e.status) for e in persistence.entries] == [
        (VoiceEntryKind.HUMAN, COMPLETED),
        (VoiceEntryKind.ASSISTANT, COMPLETED),
        (VoiceEntryKind.HUMAN, COMPLETED),
        (VoiceEntryKind.ASSISTANT, COMPLETED),
    ]


def test_a_permanent_persistence_failure_ends_the_session(recovery):
    container, persistence, _, _ = recovery
    persistence.fail_human = True
    persistence.retryable = False
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            _start(ws)
            _speak(ws)
            events = _until(ws, "session_closed")
            error = next(e for e in events if e["kind"] == "error")
            assert (error["code"], error["retryable"]) == ("persistence_failed", False)
            assert events[-1]["reason"] == "persistence_inconsistent"
            wait_for_close(ws)


def test_a_session_blocked_on_persistence_still_ends_when_its_token_expires(recovery):
    container, persistence, _, _ = recovery
    container.settings.persistence.drain_timeout_secs = 0.2
    persistence.fail_human = True
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _speak(ws)
            error = _until(ws, "error")[-1]
            assert (error["code"], error["retryable"]) == ("persistence_failed", True)
            container.auth.mark_expired("t-1")
            events = _until(ws, "session_closed", timeout=10)
            assert events[-1]["reason"] == "token_expired"
            wait_for_close(ws)
        _wait_until(lambda: session_id not in container.sessions)


class _GivingUpSTT(InMemorySTT):
    """Fails for good on its first audio, like Transcribe after exhausted reconnects."""

    async def process_frame(self, frame, direction):
        if isinstance(frame, InputAudioRawFrame):
            await super(InMemorySTT, self).process_frame(frame, direction)
            await self.push_error("transcribe gave up", force_treat_as_permanent=True)
            return
        await super().process_frame(frame, direction)


def test_an_unusable_stt_service_restarts_the_run_in_the_same_session(monkeypatch, recovery):
    container, persistence, contexts, _ = recovery
    built = []

    def build_stt(settings, language):
        stt = _GivingUpSTT() if not built else InMemorySTT()
        built.append(stt)
        return stt

    monkeypatch.setattr(session_module, "build_stt_service", build_stt)
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _speak(ws)
            events = _until(ws, "capability_restored")
            failed = next(e for e in events if e["kind"] == "error")
            assert (failed["code"], failed["retryable"]) == ("stt_failed", True)
            assert events[-1]["capability"] == "stt"
            assert container.sessions.get(session_id).run_no == 2
            _speak(ws)
            _until(ws, "turn_complete")
            end_session(ws)
    assert len(built) == 2
    # The failed utterance left nothing behind.
    assert [e.kind for e in persistence.entries] == [VoiceEntryKind.HUMAN, VoiceEntryKind.ASSISTANT]


def test_stt_restarts_are_bounded(monkeypatch, recovery):
    container, _, _, _ = recovery
    container.settings.speech.stt_max_restarts = 0
    monkeypatch.setattr(session_module, "build_stt_service", lambda *args: _GivingUpSTT())
    with TestClient(create_app(container, expiry_check_seconds=0.01)) as client:
        with client.websocket_connect("/ws/voice") as ws:
            session_id = _start(ws)
            _speak(ws)
            assert _until(ws, "error")[-1]["code"] == "stt_failed"
            _assert_quiet(ws)
            assert container.sessions.get(session_id).run_no == 1
            end_session(ws)


class _FailingMcp:
    def __init__(self) -> None:
        self.invocations = 0

    async def discover(self, servers, headers):
        from onecx_pipecat.adapters.mcp import McpDiscovery
        from onecx_pipecat.models import AgentToolSnapshot

        return McpDiscovery(
            tools=[
                AgentToolSnapshot(tool_name="lookup", server_name="crm", server_url="http://crm")
            ]
        )

    async def invoke(self, server, proposal, headers, args=None):
        self.invocations += 1
        return McpToolResult(ok=False, error="crm unreachable")


async def test_a_failed_mcp_call_yields_one_structured_continuation_per_turn():
    from onecx_pipecat.models import AgentConfigSnapshot

    container = fake_container(token="t-1")
    container.agent_config.register(
        AgentConfigSnapshot(
            agent_id="onecx-agent",
            schema_version="1",
            mcp_servers=[
                McpServerSnapshot(
                    name="crm",
                    url="http://crm",
                    unlisted_tool_permission=PermissionAction.ALWAYS_ALLOW,
                )
            ],
        )
    )
    mcp = _FailingMcp()
    container.mcp = mcp  # type: ignore[assignment]
    session = VoiceSession("s-mcp", container)
    await session.dispatch(
        StartSession(agent_id="onecx-agent", chat_id="chat-1", apm_principal_token="t-1")
    )
    emitted = []

    async def emit(event):
        emitted.append(event)

    session._emit = emit  # type: ignore[method-assign]
    first = await session.invoke_tool("crm", "lookup", {"q": "x"})
    again = await session.invoke_tool("crm", "lookup", {"q": "x"})
    assert first.unavailable and again is first
    assert mcp.invocations == 1
    assert [(e.kind, e.capability, e.server, e.tool) for e in emitted] == [
        ("degraded_capability", "mcp", "crm", "lookup")
    ]
    # A new user turn may try the tool again.
    session._new_user_turn()
    await session.invoke_tool("crm", "lookup", {})
    assert mcp.invocations == 2
    assert len(emitted) == 2
    await session.release()


def test_the_degraded_tool_result_tells_the_model_to_continue():
    result = degraded_tool_result("lookup", "crm unreachable")
    assert result["error"] == {
        "code": "tool_unavailable",
        "tool": "lookup",
        "message": "crm unreachable",
        "retryable": False,
    }
    assert "Continue without this tool" in result["instruction"]
    json.dumps(result)


# -- lifecycle races ----------------------------------------------------------


class _Socket:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.closed: int | None = None

    async def send_json(self, data: dict) -> None:
        self.sent.append(data)

    async def close(self, code: int = 1000, reason: str | None = None) -> None:
        self.closed = code


async def _ready_session(container) -> VoiceSession:
    session = VoiceSession("s-race", container, container.sessions)
    events = await session.dispatch(
        StartSession(agent_id="onecx-agent", chat_id="chat-1", apm_principal_token="t-1")
    )
    assert events[0].kind == "session_ready"
    assert "s-race" in container.sessions
    return session


async def test_a_run_that_ended_for_good_is_not_revived_by_a_racing_resume():
    container = fake_container(token="t-1")
    container.settings.voice.resume_grace_secs = 30
    session = await _ready_session(container)
    # A stop ended the run while a resume preempted it.
    await session._stop()
    session._preempted = True
    socket = _Socket()
    await session._after_run(socket)
    assert session.state is SessionState.CLOSED
    assert "s-race" not in container.sessions
    assert socket.sent[-1] == {"kind": "session_closed", "reason": "client_stopped"}
    assert socket.closed == 1000


async def test_the_watcher_keeps_enforcing_limits_after_a_failed_check(monkeypatch):
    container = fake_container(token="t-1")
    container.settings.voice.resume_grace_secs = 0.01
    container.sessions.check_interval = 0.01
    session = await _ready_session(container)
    session.state = SessionState.DETACHED
    session._detached_at = time.monotonic()
    close = session._close
    calls = []

    async def flaky_close() -> None:
        calls.append(None)
        if len(calls) == 1:
            raise RuntimeError("drain failed")
        await close()

    monkeypatch.setattr(session, "_close", flaky_close)
    session.start_watcher()
    for _ in range(200):
        if session.state is SessionState.CLOSED:
            break
        await session_module.asyncio.sleep(0.01)
    assert session.state is SessionState.CLOSED
    assert len(calls) == 2
    assert "s-race" not in container.sessions


async def test_a_failing_close_still_releases_the_session(monkeypatch):
    container = fake_container(token="t-1")
    session = await _ready_session(container)
    writer = session.writer
    assert writer is not None

    async def broken_drain(timeout=None) -> bool:
        raise RuntimeError("drain failed")

    monkeypatch.setattr(writer, "drain", broken_drain)
    with pytest.raises(RuntimeError):
        await session._close()
    assert session.state is SessionState.CLOSED
    assert "s-race" not in container.sessions
    assert writer._worker is None
