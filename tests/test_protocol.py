import pytest

from onecx_pipecat.protocol import (
    MAX_AI_CONTEXT_ENTRIES,
    MAX_AI_CONTEXT_ENTRY_CHARS,
    PROTOCOL_VERSION,
    CapabilityRestored,
    ContextUpdate,
    DegradedCapability,
    ErrorEvent,
    ResumeSession,
    SessionClosed,
    SessionReady,
    StartSession,
    decode_command,
)

_START = {
    "type": "start_session",
    "agent_id": "agent",
    "chat_id": "chat-1",
    "apm_principal_token": "tok",
}


def test_protocol_version_is_five():
    assert PROTOCOL_VERSION == 5


def test_resume_session_decodes_with_either_token_spelling():
    for token_key in ("apm_principal_token", "apm-principal-token"):
        command = decode_command(
            {"type": "resume_session", "session_id": "s-1", token_key: "tok", "authorization": "B"}
        )
        assert command == ResumeSession(
            session_id="s-1", apm_principal_token="tok", authorization="B"
        )


@pytest.mark.parametrize(
    "raw",
    [
        {"type": "resume_session", "apm_principal_token": "tok"},
        {"type": "resume_session", "session_id": "", "apm_principal_token": "tok"},
        {"type": "resume_session", "session_id": 7, "apm_principal_token": "tok"},
        {"type": "resume_session", "session_id": "s-1"},
    ],
)
def test_malformed_resume_session_is_rejected(raw):
    assert decode_command(raw) is None


def test_recovery_fields_are_additive_with_backward_compatible_defaults():
    ready = SessionReady(session_id="s", agent_id="a", schema_version="1", agent_config_version="v")
    assert ready.model_dump()["resumed"] is False
    assert ready.model_dump()["protocol_version"] == 5
    assert ErrorEvent(code="stt_failed", message="m").retryable is False
    assert DegradedCapability(reason="r").model_dump() == {
        "kind": "degraded_capability",
        "reason": "r",
        "capability": "",
        "server": "",
        "tool": "",
    }
    assert CapabilityRestored(capability="stt").model_dump() == {
        "kind": "capability_restored",
        "capability": "stt",
    }


def test_persistence_inconsistent_is_a_session_closed_reason():
    assert SessionClosed(reason="persistence_inconsistent").reason == "persistence_inconsistent"


def test_start_session_without_ai_context_defaults_to_empty():
    command = decode_command(_START)
    assert isinstance(command, StartSession)
    assert command.ai_context == []
    assert command.agent_config_version is None


@pytest.mark.parametrize("version", [None, "config-v2", ""])
def test_start_session_preserves_version_reference(version):
    command = decode_command({**_START, "agent_config_version": version})
    assert isinstance(command, StartSession)
    assert command.agent_config_version == version


@pytest.mark.parametrize("version", [3, True, {}, []])
def test_start_session_rejects_malformed_version_reference(version):
    assert decode_command({**_START, "agent_config_version": version}) is None


def test_start_session_carries_ai_context():
    command = decode_command({**_START, "ai_context": ['{"app":"x"}']})
    assert isinstance(command, StartSession)
    assert command.ai_context == ['{"app":"x"}']


def test_context_update_decodes():
    command = decode_command({"type": "context_update", "ai_context": ["a", "b"]})
    assert command == ContextUpdate(ai_context=["a", "b"])


def test_context_update_without_entries_clears_context():
    assert decode_command({"type": "context_update"}) == ContextUpdate(ai_context=[])


def test_malformed_ai_context_is_rejected():
    assert decode_command({**_START, "ai_context": "not-a-list"}) is None
    assert decode_command({**_START, "ai_context": [1]}) is None
    assert decode_command({"type": "context_update", "ai_context": None}) is None


def test_too_many_ai_context_entries_are_rejected():
    entries = ["x"] * (MAX_AI_CONTEXT_ENTRIES + 1)
    assert decode_command({"type": "context_update", "ai_context": entries}) is None


def test_oversized_ai_context_entry_is_rejected():
    entry = "x" * (MAX_AI_CONTEXT_ENTRY_CHARS + 1)
    assert decode_command({**_START, "ai_context": [entry]}) is None


@pytest.mark.parametrize(
    "reason", ["session_max_duration", "session_idle_timeout", "audio_message_too_large"]
)
def test_limit_outcomes_are_typed_session_closed_reasons(reason):
    assert SessionClosed(reason=reason).model_dump() == {
        "kind": "session_closed",
        "reason": reason,
    }


def test_session_closed_rejects_an_unknown_reason():
    with pytest.raises(ValueError):
        SessionClosed(reason="whatever")
