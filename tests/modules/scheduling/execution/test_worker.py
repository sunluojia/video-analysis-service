import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from tests.factories import accept, load_job, video_message
from video_analysis.core.common.clock import utcnow
from video_analysis.core.database.engine import Database
from video_analysis.core.storage.workspace import Workspace
from video_analysis.modules.ai.call.service import CallService
from video_analysis.modules.ai.quota.models import AiPool, AiUsage
from video_analysis.modules.ai.quota.repository import QuotaRepository
from video_analysis.modules.analysis.job.models import Job, JobStatus
from video_analysis.modules.analysis.job.repository import JobRepository
from video_analysis.modules.scheduling.execution.pipeline import Pipeline
from video_analysis.modules.scheduling.execution.worker import CLAIM_ROUNDS, Worker, WorkerLimits
from video_analysis.modules.scheduling.task.models import RetryPolicy, Task, TaskKind, TaskStatus
from video_analysis.modules.scheduling.task.repository import TaskRepository
from video_analysis.modules.scheduling.task.service import TaskService


@pytest.fixture
def worker(workspace: Workspace) -> Worker:
    @asynccontextmanager
    async def transaction():
        yield None

    database = Mock(spec=Database, transaction=transaction)
    pipeline = Mock(spec=Pipeline)
    limits = WorkerLimits(2, 2, 2, 20, 0, 2, timedelta(minutes=5), poll_interval=0.01)
    return Worker(database, pipeline, workspace, limits, "test-worker")


async def test_claim_ticks_continue_while_both_cleanup_operations_are_blocked(
    worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    recovery_started, discard_started, claimed, release = (asyncio.Event() for _ in range(4))

    async def block_cleanup(started: asyncio.Event) -> None:
        started.set()
        await release.wait()

    async def dispatch() -> None:
        if recovery_started.is_set() and discard_started.is_set():
            claimed.set()

    monkeypatch.setattr(
        worker._pipeline, "recover_expired", lambda: block_cleanup(recovery_started)
    )
    monkeypatch.setattr(worker._pipeline, "discard_expired", lambda: block_cleanup(discard_started))
    monkeypatch.setattr(worker, "_dispatch", dispatch)
    run = asyncio.create_task(worker.run())
    try:
        await asyncio.wait_for(claimed.wait(), timeout=2)
    finally:
        worker.stop()
        release.set()
        await run


async def test_dispatch_rotates_stages_and_fills_slots_with_continuous_backlog(
    worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = utcnow()
    pool = AiPool(
        uuid4(),
        20,
        100,
        dict.fromkeys((TaskKind.LISTEN, TaskKind.RECOGNIZE, TaskKind.SUMMARIZE), 1),
    )
    second_pool = AiPool(uuid4(), 20, 100, {TaskKind.LISTEN: 1})
    started = []
    profile = Mock(timeout_seconds=60)

    async def usage(_repository, pool: AiPool, _now, _listen_limit) -> AiUsage:
        waiting = {kind: now for kind in pool.shares}
        waiting[TaskKind.LISTEN] = now - timedelta(minutes=30)
        return AiUsage({}, 0, waiting)

    async def next_task(_repository, kinds, _now, _listen_limit, *, preferred_kind=None, **kwargs):
        if preferred_kind is not None:
            assert preferred_kind in kinds
            return Task(preferred_kind, uuid4())
        [kind] = kinds
        return Task(kind, uuid4())

    def start(task: Task, _profile=None) -> None:
        started.append(task.kind)

    monkeypatch.setattr(QuotaRepository, "pools", AsyncMock(return_value=[pool, second_pool]))
    monkeypatch.setattr(QuotaRepository, "lock", AsyncMock())
    monkeypatch.setattr(QuotaRepository, "usage", usage)
    monkeypatch.setattr(JobRepository, "lock_admission", AsyncMock())
    monkeypatch.setattr(TaskRepository, "next_task", next_task)
    monkeypatch.setattr(CallService, "profile", AsyncMock(return_value=profile))
    monkeypatch.setattr(worker, "_begin", AsyncMock())
    monkeypatch.setattr(worker, "_admits", AsyncMock(return_value=True))
    monkeypatch.setattr(worker, "_start", start)
    monkeypatch.setattr(worker, "_running", lambda kinds: sum(kind in kinds for kind in started))

    await worker._dispatch()

    assert started[:9] == [
        TaskKind.LISTEN,
        TaskKind.LISTEN,
        TaskKind.EXTRACT_AUDIO,
        TaskKind.FETCH,
        TaskKind.SUMMARIZE,
        TaskKind.LISTEN,
        TaskKind.EXTRACT_FRAMES,
        TaskKind.FETCH,
        TaskKind.RECOGNIZE,
    ]
    assert started.count(TaskKind.FETCH) == worker._limits.download_slots
    assert sum(kind in (TaskKind.EXTRACT_AUDIO, TaskKind.EXTRACT_FRAMES) for kind in started) == (
        worker._limits.media_slots
    )
    assert len(started) == CLAIM_ROUNDS * 2 + 4
    assert worker._wake.is_set()


async def test_claim_skips_job_with_cleanup_lock(database: Database) -> None:
    for job_id in ("locked", "available"):
        await accept(database, video_message(job_id))
    locked, available = await load_job(database, "locked"), await load_job(database, "available")

    async def claim() -> Task | None:
        async with database.transaction() as session:
            return await TaskRepository(session).next_task([TaskKind.FETCH], utcnow(), 2)

    async with database.transaction() as maintenance:
        await JobRepository(maintenance).require(Job, locked.id, lock=True)
        task = await asyncio.wait_for(claim(), timeout=2)

    assert task is not None
    assert task.job_id == available.id


async def test_full_media_backlog_allows_ready_fetch_retry_but_blocks_new_video(
    database: Database, workspace: Workspace, worker: Worker
) -> None:
    limits = replace(worker._limits, media_backlog=1)
    worker = Worker(database, worker._pipeline, workspace, limits, "test-worker")
    pool = AiPool(uuid4(), 20, 100, {TaskKind.LISTEN: 1})
    await accept(database, video_message("existing"))
    await accept(database, video_message("new"))
    existing = await load_job(database, "existing")
    async with database.transaction() as session:
        [fetch] = await TaskRepository(session).of_job(existing.id, lock=True)
        now = utcnow()
        await TaskService(session).start(fetch, now, timedelta(minutes=1), "test-worker")
        fetch.fail("retryable download failure", now, RetryPolicy(3, timedelta(0)))
        assert fetch.status == TaskStatus.READY

    claimed = await worker._claim_fetch([pool])

    assert claimed is not None
    assert claimed.job_id == existing.id
    assert (claimed.status, claimed.attempts) == (TaskStatus.RUNNING, 2)
    assert await worker._claim_fetch([pool]) is None
    assert (await load_job(database, "new")).status == JobStatus.ACCEPTED
