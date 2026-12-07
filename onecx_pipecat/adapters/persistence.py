"""Conversation persistence: durable voice entries in a chat and its history.

Persistence is keyed by chat id: a voice session is anchored to an existing
onecx-chat chat and shares its history with the typed chat. Voice turns are
written as Conversation Entries (``PUT /internal/chats/{id}/conversation-entries``),
an idempotent upsert by idempotency key: the first write allocates the entry's
sequence number, an ``IN_PROGRESS`` checkpoint's text only grows, and a terminal
(``COMPLETED``/``INTERRUPTED``) entry never changes. chat-svc copies an entry
into the chat's messages when it first becomes terminal.

``HttpChatPersistence`` talks to onecx-chat-svc; ``InMemoryPersistence``
enforces the same rules for tests and local runs.
"""

from __future__ import annotations

import time
from datetime import UTC as _UTC
from datetime import datetime
from math import ceil
from typing import Any, Protocol
from urllib.parse import quote

import httpx

from onecx_pipecat.config import ChatSettings, PersistenceSettings
from onecx_pipecat.models import StoredEntry, VoiceEntry, VoiceEntryKind, VoiceEntryStatus

# An LLM context message: ``{"role": "user" | "assistant", "content": ...}``.
HistoryMessage = dict[str, str]

_ROLE_BY_MESSAGE_TYPE = {"HUMAN": "user", "ASSISTANT": "assistant"}
_PERSISTED_KINDS = (VoiceEntryKind.HUMAN, VoiceEntryKind.ASSISTANT)
# Statuses after which a retry may succeed: the service is down or overloaded,
# or the token was rejected (401) and may have been refreshed meanwhile; that
# retry is bounded, since the session ends when its token expires. A 403 is
# final: the user lacks access to the chat, which no retry restores.
_RETRYABLE_STATUS = frozenset({401, 408, 425, 429})

INVALID_STATE = "INVALID_STATE"
IDEMPOTENCY_CONFLICT = "IDEMPOTENCY_CONFLICT"


class PersistenceError(Exception):
    """Raised when entries cannot be saved or loaded.

    ``retryable`` is true when the same request may succeed later (transport
    failures, 5xx, 429, a rejected token). ``code`` is chat-svc's problem
    ``errorCode`` when it reported one.
    """

    def __init__(self, message: str, *, retryable: bool = False, code: str = "") -> None:
        super().__init__(message)
        self.retryable = retryable
        self.code = code

    @property
    def already_terminal(self) -> bool:
        """The write was rejected because the entry is already terminal."""
        return self.code == INVALID_STATE


class ConversationPersistence(Protocol):
    async def put_entry(
        self, chat_id: str, entry: VoiceEntry, *, apm_principal_token: str = "", user_id: str = ""
    ) -> None: ...

    async def replay(
        self, chat_id: str, *, apm_principal_token: str = "", limit: int = 50
    ) -> list[HistoryMessage]: ...

    async def open_entries(
        self,
        chat_id: str,
        *,
        apm_principal_token: str = "",
        older_than_secs: float | None = None,
    ) -> list[StoredEntry]: ...

    async def history(
        self, chat_id: str, *, apm_principal_token: str = "", limit: int = 50
    ) -> list[HistoryMessage]: ...


class HttpChatPersistence:
    """Save and load conversation entries through onecx-chat-svc as the user.

    * ``put_entry``: ``PUT /internal/chats/{id}/conversation-entries``. Only
      HUMAN/ASSISTANT entries are written; other kinds are rejected.
    * ``replay``: ``GET .../conversation-entries`` (sequence order, without
      ``IN_PROGRESS`` checkpoints), used to rebuild the context on resume.
    * ``open_entries``: ``GET .../conversation-entries?status=IN_PROGRESS``,
      optionally only entries older than N seconds on chat-svc's own clock.
    * ``history``: ``GET /internal/chats/{id}/messages`` (404 means no messages
      yet), used to seed a new session, since typed chat is not yet stored as
      conversation entries.

    Failures raise ``PersistenceError`` so callers fail closed.
    """

    def __init__(
        self, settings: ChatSettings | None = None, service_auth: httpx.Auth | None = None
    ) -> None:
        self._settings = settings or ChatSettings()
        self._service_auth = service_auth
        self._client: httpx.AsyncClient | None = None

    def set_client(self, client: httpx.AsyncClient) -> None:
        """Inject a client (used by tests to avoid a live network call)."""
        self._client = client

    def _url(self, chat_id: str, resource: str) -> str:
        return f"{self._settings.base_url}/internal/chats/{quote(chat_id, safe='')}/{resource}"

    async def _request(
        self, method: str, url: str, apm_principal_token: str, **kwargs: Any
    ) -> httpx.Response:
        client = self._client or httpx.AsyncClient()
        try:
            return await client.request(
                method,
                url,
                headers={"apm-principal-token": apm_principal_token},
                auth=self._service_auth,
                **kwargs,
            )
        except httpx.HTTPError as exc:
            raise PersistenceError(f"chat service unreachable: {exc}", retryable=True) from exc
        finally:
            if client is not self._client:
                await client.aclose()

    async def put_entry(
        self, chat_id: str, entry: VoiceEntry, *, apm_principal_token: str = "", user_id: str = ""
    ) -> None:
        if entry.kind not in _PERSISTED_KINDS:
            raise PersistenceError(f"entry kind {entry.kind.value} is not persisted to the chat")
        body: dict[str, Any] = {
            "idempotencyKey": entry.idempotency_key,
            "type": entry.kind.value,
            "status": entry.status.value,
            "text": entry.text,
        }
        if entry.agent_config_version:
            body["agentConfigVersion"] = entry.agent_config_version
        if entry.kind is VoiceEntryKind.HUMAN and user_id:
            body["userId"] = user_id
        response = await self._request(
            "PUT", self._url(chat_id, "conversation-entries"), apm_principal_token, json=body
        )
        if not response.is_success:
            raise _response_error(response)

    async def _entries(
        self, chat_id: str, apm_principal_token: str, params: dict[str, Any]
    ) -> list[dict[str, Any]]:
        response = await self._request(
            "GET",
            self._url(chat_id, "conversation-entries"),
            apm_principal_token,
            params=params,
        )
        if not response.is_success:
            raise _response_error(response)
        body = _json_list(response)
        return [item for item in body if isinstance(item, dict)]

    async def replay(
        self, chat_id: str, *, apm_principal_token: str = "", limit: int = 50
    ) -> list[HistoryMessage]:
        entries = [_stored(item) for item in await self._entries(chat_id, apm_principal_token, {})]
        return replay_messages(entries, limit)

    async def open_entries(
        self,
        chat_id: str,
        *,
        apm_principal_token: str = "",
        older_than_secs: float | None = None,
    ) -> list[StoredEntry]:
        params: dict[str, Any] = {"status": VoiceEntryStatus.IN_PROGRESS.value}
        if older_than_secs is not None:
            params["modifiedBeforeSecs"] = max(0, ceil(older_than_secs))
        items = await self._entries(chat_id, apm_principal_token, params)
        # A chat-svc without the status filter returns the replay view; keep only checkpoints.
        return [
            entry
            for entry in (_stored(item) for item in items)
            if entry.status is VoiceEntryStatus.IN_PROGRESS
        ]

    async def history(
        self, chat_id: str, *, apm_principal_token: str = "", limit: int = 50
    ) -> list[HistoryMessage]:
        response = await self._request("GET", self._url(chat_id, "messages"), apm_principal_token)
        if response.status_code == 404:
            return []
        if not response.is_success:
            raise _response_error(response)
        return _to_history(_json_list(response), limit)


def _response_error(response: httpx.Response) -> PersistenceError:
    status = response.status_code
    code = ""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and isinstance(body.get("errorCode"), str):
        code = body["errorCode"]
    retryable = status >= 500 or status in _RETRYABLE_STATUS
    detail = f"chat service error: {status}" + (f" {code}" if code else "")
    return PersistenceError(detail, retryable=retryable, code=code)


def _json_list(response: httpx.Response) -> list[Any]:
    try:
        body = response.json()
    except ValueError as exc:
        raise PersistenceError("chat service returned a malformed response") from exc
    if not isinstance(body, list):
        raise PersistenceError("chat service returned a malformed response")
    return body


def _stored(item: dict[str, Any]) -> StoredEntry:
    try:
        return StoredEntry(
            idempotency_key=str(item["idempotencyKey"]),
            kind=VoiceEntryKind(str(item.get("type"))),
            text=str(item.get("text") or ""),
            status=VoiceEntryStatus(str(item.get("status") or "COMPLETED")),
            sequence=int(item.get("sequenceNumber") or 0),
            agent_config_version=str(item.get("agentConfigVersion") or ""),
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise PersistenceError("chat service returned a malformed entry") from exc


def replay_messages(entries: list[StoredEntry], limit: int) -> list[HistoryMessage]:
    """Terminal HUMAN/ASSISTANT entries in sequence order as context, newest ``limit`` kept."""
    roles = {VoiceEntryKind.HUMAN: "user", VoiceEntryKind.ASSISTANT: "assistant"}
    messages = [
        {"role": roles[entry.kind], "content": entry.text.strip()}
        for entry in sorted(entries, key=lambda e: e.sequence)
        if entry.kind in roles and entry.status.terminal and entry.text.strip()
    ]
    return messages[-limit:] if limit > 0 else []


def _to_history(messages: list[Any], limit: int) -> list[HistoryMessage]:
    """Chronological user/assistant messages, newest ``limit`` kept.

    System messages, unknown types and blank texts are skipped. Messages are
    ordered by ``creationDate`` (ISO-8601); ties and missing dates keep the
    service's order.
    """
    dated: list[tuple[datetime, int, HistoryMessage]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        role = _ROLE_BY_MESSAGE_TYPE.get(str(message.get("type")))
        text = str(message.get("text") or "").strip()
        if role is None or not text:
            continue
        dated.append(
            (_parse_date(message.get("creationDate")), index, {"role": role, "content": text})
        )
    dated.sort(key=lambda item: (item[0], item[1]))
    kept = [message for _, _, message in dated]
    return kept[-limit:] if limit > 0 else []


def _parse_date(value: Any) -> datetime:
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return datetime.min.replace(tzinfo=_UTC)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=_UTC)


class InMemoryPersistence:
    """Process-local conversation entries with chat-svc's write rules.

    * The first write of a key allocates the next sequence number of the chat.
    * The kind of an entry never changes, nor does a recorded config version.
    * Repeating the stored status and text is a no-op.
    * A terminal entry never changes (``INVALID_STATE``).
    * A checkpoint's text only grows (``IDEMPOTENCY_CONFLICT``).

    ``history`` returns the terminal entries, as chat-svc copies them into the
    chat's messages. ``persistence.max_entries_per_session`` caps each chat:
    the oldest entries are evicted beyond it.
    """

    def __init__(self, settings: PersistenceSettings | None = None) -> None:
        self._settings = settings or PersistenceSettings()
        self._chats: dict[str, dict[str, StoredEntry]] = {}
        self._modified: dict[tuple[str, str], float] = {}
        self._sequence: dict[str, int] = {}

    async def put_entry(
        self, chat_id: str, entry: VoiceEntry, *, apm_principal_token: str = "", user_id: str = ""
    ) -> None:
        if entry.kind not in _PERSISTED_KINDS:
            raise PersistenceError(f"entry kind {entry.kind.value} is not persisted to the chat")
        store = self._chats.setdefault(chat_id, {})
        key = entry.idempotency_key
        existing = store.get(key)
        if existing is None:
            self._sequence[chat_id] = self._sequence.get(chat_id, 0) + 1
            store[key] = StoredEntry(
                idempotency_key=key,
                kind=entry.kind,
                text=entry.text,
                status=entry.status,
                sequence=self._sequence[chat_id],
                agent_config_version=entry.agent_config_version,
            )
            self._modified[(chat_id, key)] = time.monotonic()
            self._evict(chat_id)
            return
        store[key] = _updated(existing, entry)
        if store[key] is not existing:
            self._modified[(chat_id, key)] = time.monotonic()

    def _evict(self, chat_id: str) -> None:
        store = self._chats[chat_id]
        while len(store) > self._settings.max_entries_per_session:
            key = next(iter(store))
            del store[key]
            self._modified.pop((chat_id, key), None)

    def chat_entries(self, chat_id: str) -> list[StoredEntry]:
        """Every stored entry of the chat, including checkpoints, in sequence order."""
        return sorted(self._chats.get(chat_id, {}).values(), key=lambda e: e.sequence)

    async def replay(
        self, chat_id: str, *, apm_principal_token: str = "", limit: int = 50
    ) -> list[HistoryMessage]:
        return replay_messages(self.chat_entries(chat_id), limit)

    async def open_entries(
        self,
        chat_id: str,
        *,
        apm_principal_token: str = "",
        older_than_secs: float | None = None,
    ) -> list[StoredEntry]:
        now = time.monotonic()
        return [
            entry
            for entry in self.chat_entries(chat_id)
            if entry.status is VoiceEntryStatus.IN_PROGRESS
            and (
                older_than_secs is None
                or now - self._modified.get((chat_id, entry.idempotency_key), now) > older_than_secs
            )
        ]

    async def history(
        self, chat_id: str, *, apm_principal_token: str = "", limit: int = 50
    ) -> list[HistoryMessage]:
        return replay_messages(self.chat_entries(chat_id), limit)


def _updated(existing: StoredEntry, entry: VoiceEntry) -> StoredEntry:
    """Apply chat-svc's update rules; the same object back means a no-op."""
    if existing.kind is not entry.kind:
        raise PersistenceError("conversation entry type must not change", code=IDEMPOTENCY_CONFLICT)
    version = entry.agent_config_version
    if existing.agent_config_version and version and existing.agent_config_version != version:
        raise PersistenceError(
            "agent configuration version must not change", code=IDEMPOTENCY_CONFLICT
        )
    if existing.status is entry.status and existing.text == entry.text:
        return existing
    if existing.status.terminal:
        raise PersistenceError("conversation entry is already terminal", code=INVALID_STATE)
    if existing.text.strip() and not entry.text.startswith(existing.text):
        raise PersistenceError(
            "checkpoint text must be cumulative and monotonic", code=IDEMPOTENCY_CONFLICT
        )
    return existing.model_copy(
        update={
            "text": entry.text,
            "status": entry.status,
            "agent_config_version": existing.agent_config_version or version,
        }
    )
