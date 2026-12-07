"""Voice-session wire protocol (version 5).

The handshake commands (``start_session``, ``resume_session``) are plain JSON text messages handled
by the endpoint before the Pipecat pipeline starts. Once the session is READY
the socket belongs to the pipeline's ``OnecxFrameSerializer``,
which additionally understands ``audio`` (and, with client turn detection,
``user_started_speaking`` / ``user_stopped_speaking``) inbound and the
streaming events below outbound.

Commands are what a client asks a session to do; events are what the session
emits back. The vocabulary is independent of the carrier so the WebSocket can
later be replaced (for example with WebRTC) without changing session behavior.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

PROTOCOL_VERSION = 5

# Bounds on page context sent by the client; larger input is rejected, not truncated.
MAX_AI_CONTEXT_ENTRIES = 20
MAX_AI_CONTEXT_ENTRY_CHARS = 8000


class StartSession(BaseModel):
    """Begin a voice session against a pinned agent configuration.

    Carries the user's OneCX tokens in the message body — never in the URL —
    so the session can authenticate them and load the chat as the user.
    ``apm_principal_token`` and ``authorization`` are the raw token values the
    user's browser presents (the latter is the ``Authorization`` header value).
    ``ai_context`` is the page context (JSON strings, as in the text chat's
    ``requestContext.aiContext``) that applies at the start of the session.
    ``agent_config_version`` selects an exact saved version id; omission or
    null selects the agent's active version.
    """

    type: Literal["start_session"] = "start_session"
    agent_id: str
    chat_id: str
    apm_principal_token: str
    authorization: str = ""
    ai_context: list[str] = []
    agent_config_version: str | None = None


class ResumeSession(BaseModel):
    """Re-attach to a disconnected voice session within its grace period.

    The tokens are verified again and must belong to the session's user. The
    session starts a fresh run whose context is replayed, in sequence order,
    from the durable conversation entries; nothing of the abandoned run is
    resumed.
    """

    type: Literal["resume_session"] = "resume_session"
    session_id: str
    apm_principal_token: str
    authorization: str = ""


class ContextUpdate(BaseModel):
    """Replace the page context; it applies from the next LLM turn on."""

    type: Literal["context_update"] = "context_update"
    ai_context: list[str] = []


class RefreshToken(BaseModel):
    """Replace the session's OneCX tokens with freshly obtained values."""

    type: Literal["refresh_token"] = "refresh_token"
    apm_principal_token: str
    authorization: str = ""


class StopSession(BaseModel):
    """End the voice session and return to typed chat."""

    type: Literal["stop"] = "stop"


Command = StartSession | ResumeSession | StopSession | RefreshToken | ContextUpdate


class SessionReady(BaseModel):
    kind: Literal["session_ready"] = "session_ready"
    session_id: str
    agent_id: str
    schema_version: str
    agent_config_version: str
    protocol_version: int = PROTOCOL_VERSION
    resumed: bool = False


class Transcript(BaseModel):
    kind: Literal["transcript"] = "transcript"
    text: str
    state: Literal["PARTIAL", "FINAL"]


class AssistantText(BaseModel):
    """One sentence of the assistant's reply, sent after its synthesis attempt."""

    kind: Literal["assistant_text"] = "assistant_text"
    text: str


class AssistantAudio(BaseModel):
    kind: Literal["assistant_audio"] = "assistant_audio"
    audio: str
    sample_rate: int
    num_channels: int = 1


class BotStartedSpeaking(BaseModel):
    kind: Literal["bot_started_speaking"] = "bot_started_speaking"


class BotStoppedSpeaking(BaseModel):
    kind: Literal["bot_stopped_speaking"] = "bot_stopped_speaking"


class UserStartedSpeaking(BaseModel):
    """A user turn started; arriving while the bot speaks, it is a barge-in."""

    kind: Literal["user_started_speaking"] = "user_started_speaking"


class UserStoppedSpeaking(BaseModel):
    """The user turn ended; the transcript now goes to the LLM."""

    kind: Literal["user_stopped_speaking"] = "user_stopped_speaking"


class Interrupted(BaseModel):
    """The user barged in; the client must drop any queued assistant audio."""

    kind: Literal["interrupted"] = "interrupted"


class TurnComplete(BaseModel):
    kind: Literal["turn_complete"] = "turn_complete"
    entry_id: str


class DegradedCapability(BaseModel):
    """A capability is unavailable (an MCP server at discovery, or one tool call).

    The session continues with the remaining capabilities; this event lets a
    client surface the degradation to the user. ``capability`` is ``mcp`` with
    the ``server`` and, for a failed call, the ``tool``.
    """

    kind: Literal["degraded_capability"] = "degraded_capability"
    reason: str = ""
    capability: str = ""
    server: str = ""
    tool: str = ""


class CapabilityRestored(BaseModel):
    """A degraded capability works again: ``persistence`` (new turns are accepted
    again) or ``stt`` (speech recognition was restarted)."""

    kind: Literal["capability_restored"] = "capability_restored"
    capability: Literal["persistence", "stt"]


class ErrorEvent(BaseModel):
    kind: Literal["error"] = "error"
    code: str
    message: str
    # True when the session keeps running and the failure may clear by itself
    # (a ``capability_restored`` follows) or on a retry by the client.
    retryable: bool = False


EndReason = Literal[
    "client_stopped",
    "token_expired",
    "context_inconsistent",
    "start_failed",
    "pipeline_ended",
    "session_max_duration",
    "session_idle_timeout",
    "audio_message_too_large",
    "persistence_inconsistent",
]


class SessionClosed(BaseModel):
    """The session ended; ``reason`` is the typed outcome."""

    kind: Literal["session_closed"] = "session_closed"
    reason: EndReason


Event = (
    SessionReady
    | Transcript
    | AssistantText
    | AssistantAudio
    | BotStartedSpeaking
    | BotStoppedSpeaking
    | UserStartedSpeaking
    | UserStoppedSpeaking
    | Interrupted
    | TurnComplete
    | ErrorEvent
    | DegradedCapability
    | CapabilityRestored
    | SessionClosed
)


def _principal_token(raw: dict) -> str | None:
    """Read the user's ``apm-principal-token`` (or its underscore alias)."""
    for key in ("apm_principal_token", "apm-principal-token"):
        value = raw.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _optional_str(raw: dict, key: str) -> str:
    value = raw.get(key)
    return value if isinstance(value, str) else ""


def _ai_context(raw: dict) -> list[str] | None:
    """Read the optional ``ai_context`` list; None when it is malformed or over the limits."""
    value = raw.get("ai_context", [])
    if not isinstance(value, list) or len(value) > MAX_AI_CONTEXT_ENTRIES:
        return None
    if not all(
        isinstance(entry, str) and len(entry) <= MAX_AI_CONTEXT_ENTRY_CHARS for entry in value
    ):
        return None
    return value


def decode_command(raw: dict) -> Command | None:
    """Turn a decoded JSON object into a typed command, or None if invalid."""
    match raw.get("type"):
        case "start_session":
            agent_id = raw.get("agent_id")
            chat_id = raw.get("chat_id")
            apm_principal_token = _principal_token(raw)
            ai_context = _ai_context(raw)
            agent_config_version = raw.get("agent_config_version")
            if (
                not isinstance(agent_id, str)
                or not agent_id
                or not isinstance(chat_id, str)
                or not chat_id
                or apm_principal_token is None
                or ai_context is None
                or (agent_config_version is not None and not isinstance(agent_config_version, str))
            ):
                return None
            return StartSession(
                agent_id=agent_id,
                chat_id=chat_id,
                apm_principal_token=apm_principal_token,
                authorization=_optional_str(raw, "authorization"),
                ai_context=ai_context,
                agent_config_version=agent_config_version,
            )
        case "resume_session":
            session_id = raw.get("session_id")
            apm_principal_token = _principal_token(raw)
            if not isinstance(session_id, str) or not session_id or apm_principal_token is None:
                return None
            return ResumeSession(
                session_id=session_id,
                apm_principal_token=apm_principal_token,
                authorization=_optional_str(raw, "authorization"),
            )
        case "context_update":
            ai_context = _ai_context(raw)
            if ai_context is None:
                return None
            return ContextUpdate(ai_context=ai_context)
        case "refresh_token":
            apm_principal_token = _principal_token(raw)
            if apm_principal_token is None:
                return None
            return RefreshToken(
                apm_principal_token=apm_principal_token,
                authorization=_optional_str(raw, "authorization"),
            )
        case "stop":
            return StopSession()
        case _:
            return None
