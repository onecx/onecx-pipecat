import json

import httpx
import pytest

from onecx_pipecat.adapters import HttpChatPersistence, InMemoryPersistence
from onecx_pipecat.adapters.persistence import PersistenceError
from onecx_pipecat.config import ChatSettings
from onecx_pipecat.models import VoiceEntry, VoiceEntryKind, VoiceEntryStatus


def _persistence(handler, service_auth: httpx.Auth | None = None) -> HttpChatPersistence:
    adapter = HttpChatPersistence(ChatSettings(base_url="http://chat"), service_auth)
    adapter.set_client(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    return adapter


def _entry(kind=VoiceEntryKind.ASSISTANT, text="x", key="k", status=VoiceEntryStatus.COMPLETED):
    return VoiceEntry(kind=kind, text=text, idempotency_key=key, status=status)


async def test_puts_a_human_entry_with_its_author():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["method"] = request.method
        seen["token"] = request.headers["apm-principal-token"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(204)

    await _persistence(handler).put_entry(
        "c 1",
        VoiceEntry(
            kind=VoiceEntryKind.HUMAN,
            text="hello",
            idempotency_key="voice:s:r1:u1",
            agent_config_version="config-v2",
        ),
        apm_principal_token="tok",
        user_id="user-1",
    )
    assert seen["url"] == "http://chat/internal/chats/c%201/conversation-entries"
    assert seen["method"] == "PUT"
    assert seen["token"] == "tok"
    assert seen["body"] == {
        "idempotencyKey": "voice:s:r1:u1",
        "type": "HUMAN",
        "status": "COMPLETED",
        "text": "hello",
        "agentConfigVersion": "config-v2",
        "userId": "user-1",
    }


async def test_puts_an_assistant_checkpoint_without_author_or_empty_version():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(204)

    await _persistence(handler).put_entry(
        "c",
        _entry(text="Sentence 1.", key="a1", status=VoiceEntryStatus.IN_PROGRESS),
        user_id="user-1",
    )
    assert seen["body"] == {
        "idempotencyKey": "a1",
        "type": "ASSISTANT",
        "status": "IN_PROGRESS",
        "text": "Sentence 1.",
    }


async def test_requests_carry_the_service_auth():
    class Bearer(httpx.Auth):
        def auth_flow(self, request):
            request.headers["Authorization"] = "Bearer svc"
            yield request

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(204) if request.method == "PUT" else httpx.Response(200, json=[])

    adapter = _persistence(handler, Bearer())
    await adapter.put_entry("c", _entry())
    await adapter.history("c")
    await adapter.replay("c")
    await adapter.open_entries("c")
    assert seen == ["Bearer svc"] * 4


@pytest.mark.parametrize(
    ("response", "retryable", "code"),
    [
        (httpx.Response(500), True, ""),
        (httpx.Response(503), True, ""),
        (httpx.Response(429), True, ""),
        (httpx.Response(401), True, ""),
        (httpx.Response(403), False, ""),
        (httpx.Response(404), False, ""),
        (httpx.Response(400, json={"errorCode": "INVALID_STATE"}), False, "INVALID_STATE"),
        (
            httpx.Response(400, json={"errorCode": "IDEMPOTENCY_CONFLICT"}),
            False,
            "IDEMPOTENCY_CONFLICT",
        ),
    ],
)
async def test_put_failures_are_classified(response, retryable, code):
    with pytest.raises(PersistenceError) as raised:
        await _persistence(lambda request: response).put_entry("c", _entry(), user_id="u")
    assert raised.value.retryable is retryable
    assert raised.value.code == code
    assert raised.value.already_terminal is (code == "INVALID_STATE")


async def test_put_transport_error_is_retryable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    with pytest.raises(PersistenceError) as raised:
        await _persistence(handler).put_entry("c", _entry())
    assert raised.value.retryable


async def test_non_chat_entry_kinds_are_rejected():
    adapter = _persistence(lambda request: httpx.Response(204))
    with pytest.raises(PersistenceError) as raised:
        await adapter.put_entry("c", _entry(kind=VoiceEntryKind.TOOL_RESULT))
    assert not raised.value.retryable


async def test_replay_returns_terminal_entries_in_sequence_order():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(
            200,
            json=[
                {
                    "idempotencyKey": "b",
                    "type": "ASSISTANT",
                    "text": "second",
                    "status": "INTERRUPTED",
                    "sequenceNumber": 2,
                },
                {
                    "idempotencyKey": "a",
                    "type": "HUMAN",
                    "text": "first",
                    "status": "COMPLETED",
                    "sequenceNumber": 1,
                },
                {
                    "idempotencyKey": "c",
                    "type": "HUMAN",
                    "text": " ",
                    "status": "COMPLETED",
                    "sequenceNumber": 3,
                },
                {
                    "idempotencyKey": "d",
                    "type": "HUMAN",
                    "text": "third",
                    "status": "COMPLETED",
                    "sequenceNumber": 4,
                },
            ],
        )

    adapter = _persistence(handler)
    assert await adapter.replay("c") == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "second"},
        {"role": "user", "content": "third"},
    ]
    assert seen["url"] == "http://chat/internal/chats/c/conversation-entries"
    assert await adapter.replay("c", limit=1) == [{"role": "user", "content": "third"}]


async def test_open_entries_asks_for_in_progress_checkpoints_by_age():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(
            200,
            json=[
                {
                    "idempotencyKey": "voice:s:r1:a1",
                    "type": "ASSISTANT",
                    "text": "Hel",
                    "status": "IN_PROGRESS",
                    "sequenceNumber": 7,
                    "agentConfigVersion": "v3",
                }
            ],
        )

    adapter = _persistence(handler)
    [entry] = await adapter.open_entries("c")
    assert (entry.idempotency_key, entry.text, entry.status, entry.sequence) == (
        "voice:s:r1:a1",
        "Hel",
        VoiceEntryStatus.IN_PROGRESS,
        7,
    )
    assert entry.agent_config_version == "v3"
    await adapter.open_entries("c", older_than_secs=3660.2)
    assert seen == [
        {"status": "IN_PROGRESS"},
        {"status": "IN_PROGRESS", "modifiedBeforeSecs": "3661"},
    ]


async def test_open_entries_ignore_terminal_entries_of_a_service_without_the_filter():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {"idempotencyKey": "a", "type": "ASSISTANT", "text": "x", "status": "COMPLETED"},
                {"idempotencyKey": "b", "type": "ASSISTANT", "text": "y", "status": "IN_PROGRESS"},
            ],
        )

    entries = await _persistence(handler).open_entries("c")
    assert [e.idempotency_key for e in entries] == ["b"]


@pytest.mark.parametrize(
    "response",
    [httpx.Response(404), httpx.Response(200, json={}), httpx.Response(200, json=[{"x": 1}])],
)
async def test_entry_reads_fail_closed(response):
    with pytest.raises(PersistenceError):
        await _persistence(lambda request: response).replay("c")


async def test_history_orders_filters_and_truncates():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["token"] = request.headers["apm-principal-token"]
        return httpx.Response(
            200,
            json=[
                {"type": "ASSISTANT", "text": "third", "creationDate": "2026-01-01T10:00:03Z"},
                {"type": "SYSTEM", "text": "hidden", "creationDate": "2026-01-01T10:00:00Z"},
                {"type": "HUMAN", "text": "first", "creationDate": "2026-01-01T10:00:01Z"},
                {"type": "TOOL", "text": "unknown", "creationDate": "2026-01-01T10:00:02Z"},
                {"type": "HUMAN", "text": "  ", "creationDate": "2026-01-01T10:00:02Z"},
                {"type": "HUMAN", "text": "second", "creationDate": "2026-01-01T10:00:02+00:00"},
            ],
        )

    adapter = _persistence(handler)
    assert await adapter.history("c", apm_principal_token="tok", limit=50) == [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "third"},
    ]
    assert seen == {"url": "http://chat/internal/chats/c/messages", "token": "tok"}
    assert await adapter.history("c", limit=2) == [
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": "third"},
    ]


async def test_history_of_a_chat_without_messages_is_empty():
    assert await _persistence(lambda request: httpx.Response(404)).history("c") == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(403),
        httpx.Response(500),
        httpx.Response(200, text="nope"),
        httpx.Response(200, json={}),
    ],
)
async def test_history_failures_raise(response):
    with pytest.raises(PersistenceError):
        await _persistence(lambda request: response).history("c")


async def test_in_memory_history_maps_terminal_human_and_assistant_entries():
    store = InMemoryPersistence()
    await store.put_entry("c", _entry(kind=VoiceEntryKind.HUMAN, text="hi", key="h"))
    await store.put_entry("c", _entry(text="yo", key="a"))
    await store.put_entry("c", _entry(text="still", key="b", status=VoiceEntryStatus.IN_PROGRESS))
    with pytest.raises(PersistenceError):
        await store.put_entry("c", _entry(kind=VoiceEntryKind.TOOL_RESULT, key="t"))
    expected = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    assert await store.history("c") == expected
    assert await store.replay("c") == expected


async def test_in_memory_store_follows_the_chat_service_write_rules():
    store = InMemoryPersistence()
    checkpoint = VoiceEntryStatus.IN_PROGRESS
    await store.put_entry("c", _entry(kind=VoiceEntryKind.HUMAN, text="q", key="h"))
    await store.put_entry("c", _entry(text="Hel", key="a", status=checkpoint))
    # Sequence numbers are allocated on the first write and never change.
    await store.put_entry("c", _entry(text="Hello", key="a", status=checkpoint))
    assert [(e.idempotency_key, e.sequence) for e in store.chat_entries("c")] == [
        ("h", 1),
        ("a", 2),
    ]
    # Checkpoint text only grows.
    with pytest.raises(PersistenceError) as raised:
        await store.put_entry("c", _entry(text="Help", key="a", status=checkpoint))
    assert raised.value.code == "IDEMPOTENCY_CONFLICT"
    # The kind never changes.
    with pytest.raises(PersistenceError):
        await store.put_entry("c", _entry(kind=VoiceEntryKind.HUMAN, text="Hello", key="a"))
    await store.put_entry("c", _entry(text="Hello world", key="a"))
    # An identical retry is a no-op; any other change of a terminal entry is rejected.
    await store.put_entry("c", _entry(text="Hello world", key="a"))
    with pytest.raises(PersistenceError) as raised:
        await store.put_entry(
            "c", _entry(text="Hello world", key="a", status=VoiceEntryStatus.INTERRUPTED)
        )
    assert raised.value.already_terminal
    assert [e.status for e in store.chat_entries("c")] == [
        VoiceEntryStatus.COMPLETED,
        VoiceEntryStatus.COMPLETED,
    ]


async def test_in_memory_store_keeps_a_recorded_config_version():
    store = InMemoryPersistence()
    checkpoint = VoiceEntryStatus.IN_PROGRESS
    await store.put_entry("c", _entry(text="a", key="k", status=checkpoint))
    entry = VoiceEntry(
        kind=VoiceEntryKind.ASSISTANT,
        text="ab",
        idempotency_key="k",
        status=checkpoint,
        agent_config_version="v1",
    )
    await store.put_entry("c", entry)
    with pytest.raises(PersistenceError) as raised:
        await store.put_entry(
            "c", entry.model_copy(update={"text": "abc", "agent_config_version": "v2"})
        )
    assert raised.value.code == "IDEMPOTENCY_CONFLICT"


async def test_in_memory_open_entries_filter_by_age():
    store = InMemoryPersistence()
    await store.put_entry("c", _entry(text="open", key="a", status=VoiceEntryStatus.IN_PROGRESS))
    await store.put_entry("c", _entry(text="done", key="b"))
    assert [e.idempotency_key for e in await store.open_entries("c")] == ["a"]
    assert await store.open_entries("c", older_than_secs=60) == []
