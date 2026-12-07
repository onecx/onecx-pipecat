"""Session-scoped, ordered and retried writes of durable conversation entries.

``EntryWriter`` belongs to a voice session, not to one run of its pipeline, so
it outlives disconnects. It sends one write at a time, in submission order,
which keeps chat-svc's sequence numbers in conversation order (a human entry
before its reply, an interrupted reply before the next human entry):

* A key is written by one request at a time. A newer write of a key that is
  still queued replaces the queued one in place, so checkpoints coalesce and
  an older checkpoint can never land after a newer one.
* A retryable failure blocks the writer: it emits one retryable
  ``persistence_failed``, retries the same write (the PUT is idempotent) with
  exponential backoff and, once the queue has drained, unblocks and emits
  ``capability_restored{persistence}``. While blocked, the session takes no new
  turns.
* A non-retryable failure is fatal: the history could diverge, so the writer
  fails every pending write and reports it so the session can end.

The writer keeps a ledger of the keys whose latest durable state is
``IN_PROGRESS``; :meth:`reconcile_open` terminalizes them as ``INTERRUPTED``
when their run is abandoned.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from onecx_pipecat.adapters.persistence import PersistenceError
from onecx_pipecat.models import VoiceEntry, VoiceEntryStatus
from onecx_pipecat.protocol import CapabilityRestored, ErrorEvent, Event

logger = logging.getLogger(__name__)

Write = Callable[[VoiceEntry], Awaitable[None]]
Emit = Callable[[Event], Awaitable[None]]


@dataclass
class _Pending:
    entry: VoiceEntry
    reconcile: bool = False
    futures: list[asyncio.Future[None]] = field(default_factory=list)


def _quiet(future: asyncio.Future[None]) -> None:
    """Mark a failure as retrieved; nobody has to await a write."""
    if not future.cancelled():
        future.exception()


class EntryWriter:
    def __init__(
        self,
        write: Write,
        *,
        retry_initial_secs: float = 0.5,
        retry_max_secs: float = 10.0,
        on_fatal: Callable[[PersistenceError], Awaitable[None]] | None = None,
    ) -> None:
        self._write = write
        self._retry_initial = retry_initial_secs
        self._retry_max = retry_max_secs
        self._on_fatal = on_fatal
        # Where events go; the session points it at the attached run, or None.
        self.emit: Emit | None = None
        self._queue: deque[_Pending] = deque()
        self._queued: dict[str, _Pending] = {}
        self._open: dict[str, VoiceEntry] = {}
        self._done: set[str] = set()
        self._worker: asyncio.Task[None] | None = None
        self._idle = asyncio.Event()
        self._idle.set()
        self._blocked = False
        self._blocked_event = asyncio.Event()
        self._failure: PersistenceError | None = None

    @property
    def blocked(self) -> bool:
        """A write failed and is being retried; no new turns until it succeeds."""
        return self._blocked

    async def wait_blocked(self) -> None:
        """Return once a write failure blocks the writer; at once while it is blocked."""
        await self._blocked_event.wait()

    @property
    def failed(self) -> bool:
        return self._failure is not None

    @property
    def open_entries(self) -> dict[str, VoiceEntry]:
        """Durable ``IN_PROGRESS`` checkpoints, by key."""
        return dict(self._open)

    def has_pending(self, key: str) -> bool:
        return key in self._queued or any(p.entry.idempotency_key == key for p in self._queue)

    def submit(self, entry: VoiceEntry, *, reconcile: bool = False) -> asyncio.Future[None]:
        """Queue a write; the future resolves once it (or a newer write of the key) is durable.

        With ``reconcile`` an "already terminal" rejection counts as success.
        """
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        future.add_done_callback(_quiet)
        key = entry.idempotency_key
        if self._failure is not None:
            future.set_exception(self._failure)
            return future
        if key in self._done:
            future.set_result(None)
            return future
        pending = self._queued.get(key)
        if pending is not None:
            if not (pending.entry.status.terminal and not entry.status.terminal):
                pending.entry = entry
                pending.reconcile = reconcile
            pending.futures.append(future)
            return future
        pending = _Pending(entry, reconcile, [future])
        self._queue.append(pending)
        self._queued[key] = pending
        self._idle.clear()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="entry-writer")
        return future

    async def drain(self, timeout: float | None = None) -> bool:
        """Wait until every queued write is durable; False on timeout or a fatal failure."""
        try:
            await asyncio.wait_for(self._idle.wait(), timeout)
        except TimeoutError:
            return False
        return self._failure is None

    def reconcile_open(self) -> list[asyncio.Future[None]]:
        """Queue ``INTERRUPTED`` for every open checkpoint that has no write pending."""
        return [
            self.submit(
                entry.model_copy(update={"status": VoiceEntryStatus.INTERRUPTED}), reconcile=True
            )
            for key, entry in list(self._open.items())
            if not self.has_pending(key)
        ]

    async def close(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None

    async def _emit(self, event: Event) -> None:
        if self.emit is None:
            return
        try:
            await self.emit(event)
        except Exception:  # noqa: BLE001 - reporting must never break the writer
            logger.exception("Could not report a persistence state change")

    async def _run(self) -> None:
        while True:
            while self._queue:
                pending = self._queue[0]
                # From now on a newer write of this key queues behind this one.
                if self._queued.get(pending.entry.idempotency_key) is pending:
                    del self._queued[pending.entry.idempotency_key]
                if not await self._write_with_retry(pending):
                    return
                self._queue.popleft()
                self._record(pending.entry)
                for future in pending.futures:
                    if not future.done():
                        future.set_result(None)
            if not self._blocked:
                break
            self._set_blocked(False)
            logger.info("Conversation persistence restored")
            # Reporting may yield; writes submitted meanwhile are picked up above,
            # since this task still counts as the running worker.
            await self._emit(CapabilityRestored(capability="persistence"))
        # No await between the last queue check and here, so nothing is stranded.
        self._idle.set()

    async def _write_with_retry(self, pending: _Pending) -> bool:
        delay = self._retry_initial
        while True:
            try:
                await self._write(pending.entry)
                return True
            except PersistenceError as exc:
                if pending.reconcile and exc.already_terminal:
                    return True
                if not exc.retryable:
                    await self._fail(exc)
                    return False
                if not self._blocked:
                    self._set_blocked(True)
                    logger.warning("Conversation entry write failed, retrying: %s", exc)
                    await self._emit(
                        ErrorEvent(
                            code="persistence_failed",
                            message="conversation could not be saved; retrying",
                            retryable=True,
                        )
                    )
            except Exception as exc:  # noqa: BLE001 - an unexpected adapter error is fatal
                await self._fail(PersistenceError(str(exc)))
                return False
            await asyncio.sleep(delay)
            delay = min(delay * 2, self._retry_max)

    def _set_blocked(self, blocked: bool) -> None:
        self._blocked = blocked
        if blocked:
            self._blocked_event.set()
        else:
            self._blocked_event.clear()

    def _record(self, entry: VoiceEntry) -> None:
        key = entry.idempotency_key
        if entry.status.terminal:
            self._open.pop(key, None)
            self._done.add(key)
        else:
            self._open[key] = entry

    async def _fail(self, failure: PersistenceError) -> None:
        logger.error("Conversation entry write failed permanently: %s", failure)
        self._failure = failure
        self._set_blocked(False)
        for pending in self._queue:
            for future in pending.futures:
                if not future.done():
                    future.set_exception(failure)
        self._queue.clear()
        self._queued.clear()
        self._idle.set()
        await self._emit(
            ErrorEvent(
                code="persistence_failed",
                message="conversation could not be saved consistently",
                retryable=False,
            )
        )
        if self._on_fatal is not None:
            await self._on_fatal(failure)
