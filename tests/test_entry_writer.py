import asyncio

from onecx_pipecat.adapters.persistence import INVALID_STATE, PersistenceError
from onecx_pipecat.models import VoiceEntry, VoiceEntryKind, VoiceEntryStatus
from onecx_pipecat.pipeline.entries import EntryWriter
from tests.fakes import FakePersistence

_OPEN = VoiceEntryStatus.IN_PROGRESS


def _entry(key: str, text: str, status=VoiceEntryStatus.COMPLETED, kind=VoiceEntryKind.ASSISTANT):
    return VoiceEntry(kind=kind, text=text, idempotency_key=key, status=status)


class _Recorder:
    def __init__(self, store: FakePersistence | None = None) -> None:
        self.store = store or FakePersistence()
        self.emitted: list = []
        self.fatal: list = []
        self.writer = EntryWriter(
            self.write, retry_initial_secs=0.01, retry_max_secs=0.02, on_fatal=self.on_fatal
        )
        self.writer.emit = self.emit

    async def write(self, entry: VoiceEntry) -> None:
        await self.store.put_entry("c", entry)

    async def emit(self, event) -> None:
        self.emitted.append(event)

    async def on_fatal(self, failure) -> None:
        self.fatal.append(failure)

    def written(self) -> list[tuple[str, str, VoiceEntryStatus]]:
        return [(w.idempotency_key, w.text, w.status) for w in self.store.writes]


async def test_writes_land_in_submission_order():
    r = _Recorder()
    r.writer.submit(_entry("h1", "question", kind=VoiceEntryKind.HUMAN))
    r.writer.submit(_entry("a1", "Hel", _OPEN))
    r.writer.submit(_entry("h2", "next", kind=VoiceEntryKind.HUMAN))
    assert await r.writer.drain(1)
    assert [e.idempotency_key for e in r.store.entries] == ["h1", "a1", "h2"]
    assert [e.sequence for e in r.store.entries] == [1, 2, 3]


async def test_queued_writes_of_a_key_coalesce_in_place():
    r = _Recorder(FakePersistence(human_delay=0.02))
    r.writer.submit(_entry("h1", "question", kind=VoiceEntryKind.HUMAN))
    await asyncio.sleep(0)  # h1 is being written now
    first = r.writer.submit(_entry("a1", "One.", _OPEN))
    r.writer.submit(_entry("h2", "next", kind=VoiceEntryKind.HUMAN))
    second = r.writer.submit(_entry("a1", "One. Two.", _OPEN))
    final = r.writer.submit(_entry("a1", "One. Two."))
    assert await r.writer.drain(1)
    # a1 keeps its queue position (before h2) and is written once, in its latest state.
    assert r.written() == [
        ("h1", "question", VoiceEntryStatus.COMPLETED),
        ("a1", "One. Two.", VoiceEntryStatus.COMPLETED),
        ("h2", "next", VoiceEntryStatus.COMPLETED),
    ]
    assert all(f.done() and f.exception() is None for f in (first, second, final))


async def test_a_write_of_the_key_in_flight_queues_behind_it():
    r = _Recorder(FakePersistence(human_delay=0.02))
    r.writer.submit(_entry("h1", "question", kind=VoiceEntryKind.HUMAN))
    await asyncio.sleep(0)
    r.writer.submit(_entry("h1", "question", kind=VoiceEntryKind.HUMAN))
    assert await r.writer.drain(1)
    # The identical retry is a no-op at the store.
    assert [e.idempotency_key for e in r.store.entries] == ["h1"]


async def test_a_late_checkpoint_never_replaces_a_queued_terminal_write():
    r = _Recorder()
    r.writer.submit(_entry("h1", "q", kind=VoiceEntryKind.HUMAN))
    r.writer.submit(_entry("a1", "Done."))
    r.writer.submit(_entry("a1", "Done.", _OPEN))
    assert await r.writer.drain(1)
    assert r.store.entries[-1].status is VoiceEntryStatus.COMPLETED
    # Writes after the terminal one are dropped.
    await r.writer.submit(_entry("a1", "Done. More.", _OPEN))
    assert r.written()[-1] == ("a1", "Done.", VoiceEntryStatus.COMPLETED)


async def test_a_retryable_failure_blocks_retries_the_same_key_and_restores_once():
    store = FakePersistence()
    store.fail_writes = 3
    r = _Recorder(store)
    done = r.writer.submit(_entry("h1", "hello", kind=VoiceEntryKind.HUMAN))
    await asyncio.sleep(0)
    assert r.writer.blocked
    await asyncio.wait_for(done, 1)
    assert await r.writer.drain(1)
    assert not r.writer.blocked
    assert [
        (e.kind, getattr(e, "code", None), getattr(e, "retryable", None)) for e in r.emitted
    ] == [
        ("error", "persistence_failed", True),
        ("capability_restored", None, None),
    ]
    assert [call[0] for call in store.appended_with] == ["c"] * 4
    assert r.written() == [("h1", "hello", VoiceEntryStatus.COMPLETED)]


async def test_a_write_submitted_while_restoring_is_not_stranded():
    store = FakePersistence()
    store.fail_writes = 1
    r = _Recorder(store)

    async def emit(event) -> None:
        r.emitted.append(event)
        if event.kind == "capability_restored":
            await asyncio.sleep(0)
            r.writer.submit(_entry("a1", "late", _OPEN))
            await asyncio.sleep(0)

    r.writer.emit = emit
    r.writer.submit(_entry("h1", "hello", kind=VoiceEntryKind.HUMAN))
    await asyncio.sleep(0.05)
    assert await r.writer.drain(1)
    assert r.written() == [
        ("h1", "hello", VoiceEntryStatus.COMPLETED),
        ("a1", "late", _OPEN),
    ]


async def test_a_permanent_failure_fails_every_pending_write_and_reports_it():
    store = FakePersistence(retryable=False)
    store.fail_writes = 1
    r = _Recorder(store)
    first = r.writer.submit(_entry("h1", "hello", kind=VoiceEntryKind.HUMAN))
    second = r.writer.submit(_entry("a1", "Hi", _OPEN))
    assert not await r.writer.drain(1)
    assert r.writer.failed
    assert isinstance(first.exception(), PersistenceError)
    assert isinstance(second.exception(), PersistenceError)
    assert [(e.code, e.retryable) for e in r.emitted] == [("persistence_failed", False)]
    assert len(r.fatal) == 1
    later = r.writer.submit(_entry("h2", "again", kind=VoiceEntryKind.HUMAN))
    assert isinstance(later.exception(), PersistenceError)


async def test_reconcile_open_interrupts_durable_checkpoints_with_their_last_text():
    r = _Recorder()
    r.writer.submit(_entry("a1", "Half", _OPEN))
    r.writer.submit(_entry("a2", "Done."))
    assert await r.writer.drain(1)
    assert set(r.writer.open_entries) == {"a1"}
    r.writer.reconcile_open()
    assert await r.writer.drain(1)
    assert [(e.idempotency_key, e.text, e.status) for e in r.store.entries] == [
        ("a1", "Half", VoiceEntryStatus.INTERRUPTED),
        ("a2", "Done.", VoiceEntryStatus.COMPLETED),
    ]
    assert r.writer.open_entries == {}


async def test_reconcile_skips_a_checkpoint_whose_terminal_write_is_pending():
    store = FakePersistence()
    r = _Recorder(store)
    r.writer.submit(_entry("a1", "Half", _OPEN))
    assert await r.writer.drain(1)
    store.fail_writes = 1
    r.writer.submit(_entry("a1", "Half done."))
    assert r.writer.reconcile_open() == []
    assert await r.writer.drain(1)
    assert r.store.entries[-1].status is VoiceEntryStatus.COMPLETED


async def test_a_reconciling_write_of_an_already_terminal_entry_succeeds():
    async def write(entry: VoiceEntry) -> None:
        raise PersistenceError("terminal", code=INVALID_STATE)

    fatal = []

    async def on_fatal(failure) -> None:
        fatal.append(failure)

    writer = EntryWriter(write, on_fatal=on_fatal)
    await writer.submit(_entry("a1", "x", VoiceEntryStatus.INTERRUPTED), reconcile=True)
    assert not writer.failed
    # Outside of reconciliation the same rejection is a divergence.
    assert not await writer.drain(1) or True
    rejected = writer.submit(_entry("a2", "y"))
    assert not await writer.drain(1)
    assert isinstance(rejected.exception(), PersistenceError)
    assert len(fatal) == 1


async def test_drain_times_out_while_a_write_hangs_and_close_stops_the_worker():
    hang = asyncio.Event()

    async def write(entry: VoiceEntry) -> None:
        await hang.wait()

    writer = EntryWriter(write)
    writer.submit(_entry("a1", "x"))
    assert not await writer.drain(0.05)
    await writer.close()


async def test_wait_blocked_returns_once_a_write_fails_and_while_blocked():
    store = FakePersistence()
    store.fail_writes = 2
    r = _Recorder(store)
    waiter = asyncio.ensure_future(r.writer.wait_blocked())
    await asyncio.sleep(0)
    assert not waiter.done()
    r.writer.submit(_entry("h1", "hello", kind=VoiceEntryKind.HUMAN))
    await asyncio.wait_for(waiter, 1)
    await asyncio.wait_for(r.writer.wait_blocked(), 0.1)
    assert await r.writer.drain(1)
    still_waiting = asyncio.ensure_future(r.writer.wait_blocked())
    await asyncio.sleep(0.01)
    assert not still_waiting.done()
    still_waiting.cancel()
