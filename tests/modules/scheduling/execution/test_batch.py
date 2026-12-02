import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from sqlalchemy import select

from tests.factories import accept, configure_ai, emitted, events, load_job, summary_message
from tests.modules.scheduling.execution.fakes import USAGE, Setup, wait_until
from video_analysis.core.database.engine import Database
from video_analysis.core.storage.workspace import Workspace
from video_analysis.modules.ai.batch.repository import BatchJobRepository
from video_analysis.modules.ai.batch.tables import ai_batch_jobs
from video_analysis.modules.ai.call.models import BAILIAN_BATCH, AiProfile
from video_analysis.modules.ai.call.tables import ai_calls
from video_analysis.modules.analysis.job.models import JobStatus, SummaryInput
from video_analysis.modules.analysis.job.results import RedundantDrop, SummaryDecision
from video_analysis.modules.scheduling.execution.batch import BatchLimits, BatchRunner
from video_analysis.modules.scheduling.execution.ports import (
    Answer,
    BatchAi,
    BatchProgress,
    VideoMaterial,
)
from video_analysis.modules.scheduling.task.models import TaskKind


class FakeBatchAi(BatchAi):
    """请求行就是任务 ID；设置 results 之前，提交的任务一直在处理中。"""

    def __init__(self, *, too_large: str = "超长") -> None:
        self.too_large = too_large
        self.submitted: list[list[str]] = []
        self.request_candidates: dict[str, list[str]] = {}
        self.submit_error: Exception | None = None
        self.submitting = asyncio.Event()
        self.gate = asyncio.Event()
        self.gate.set()
        self.results: dict[str, Answer[Any] | Exception] | None = None

    async def request(
        self,
        request_id: str,
        profile: AiProfile,
        kind: TaskKind,
        material: VideoMaterial | Sequence[str],
    ) -> bytes | None:
        if kind == TaskKind.SUMMARIZE:
            assert not isinstance(material, VideoMaterial)
            self.request_candidates[request_id] = list(material)
        return None if self.too_large in material else f"{request_id}\n".encode()

    async def submit(self, profile: AiProfile, requests: bytes) -> str:
        self.submitting.set()
        await self.gate.wait()
        if self.submit_error:
            raise self.submit_error
        self.submitted.append(requests.decode().split())
        return f"batch-{len(self.submitted)}"

    async def check(self, profile: AiProfile, kind: TaskKind, batch_id: str) -> BatchProgress:
        if self.results is None:
            return BatchProgress("in_progress", 0, 0)
        return BatchProgress("completed", len(self.results), 0, self.results)


def runner(setup: Setup, ai: FakeBatchAi, **limits: Any) -> BatchRunner:
    settings = {
        "max_items": 2,
        "max_bytes": 1_000_000,
        "flush_after": timedelta(hours=1),
        "poll_interval": timedelta(milliseconds=20),
        "max_active": 5,
    }
    batch_limits = BatchLimits(**settings | limits)
    return BatchRunner(setup.database, setup.pipeline, ai, batch_limits, "test-worker")


@asynccontextmanager
async def batching(setup: Setup, ai: FakeBatchAi, **limits: Any) -> AsyncIterator[None]:
    instance = runner(setup, ai, **limits)
    running = asyncio.create_task(instance.run())
    try:
        yield
    finally:
        instance.stop()
        await running


def submitted(ai: FakeBatchAi) -> Callable[[], Awaitable[bool]]:
    async def found() -> bool:
        return bool(ai.submitted)

    return found


async def accept_summaries(database: Database, *tags: str) -> None:
    await configure_ai(database, params={BAILIAN_BATCH: True})
    for index, tag in enumerate(tags):
        await accept(database, summary_message(tag, job_id=f"s-{index}", ai_batch_mode=True))


async def test_requests_wait_for_a_full_batch_and_settle_like_realtime_answers(
    database: Database, workspace: Workspace
) -> None:
    setup = Setup(database, workspace)
    ai = FakeBatchAi()
    await accept_summaries(database, "美妆")

    async with setup.running(), batching(setup, ai):
        await asyncio.sleep(0.2)
        assert ai.submitted == []
        await accept(database, summary_message("穿搭", job_id="s-1", ai_batch_mode=True))
        await wait_until(submitted(ai))
        [requests] = ai.submitted
        ai.results = {request: Answer(SummaryDecision(), USAGE) for request in requests}
        await wait_until(emitted(database, job_id="s-1", type="job", status="completed"))

    assert setup.ai.summary_candidates == []
    [first] = await events(database, job_id="s-0", type="job", status="completed")
    assert first["result"]["tags"] == ["美妆"]
    async with database.engine.connect() as connection:
        calls = (await connection.execute(select(ai_calls.c.ai_batch, ai_calls.c.outcome))).all()
        [job] = (await connection.execute(select(ai_batch_jobs))).mappings().all()
    assert calls == [(True, "succeeded")] * 2
    assert (job["remote_id"], job["status"], job["request_count"]) == ("batch-1", "completed", 2)
    assert job["finished_at"] is not None


async def test_batch_summary_settles_against_the_submitted_candidate_ids(
    database: Database, workspace: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = Setup(database, workspace)
    ai = FakeBatchAi()
    await configure_ai(database, params={BAILIAN_BATCH: True})
    await accept(database, summary_message("帽子", "帽饰", "穿搭", ai_batch_mode=True))
    await runner(setup, ai, flush_after=timedelta(0))._pack()
    [[request_id]] = ai.submitted
    assert ai.request_candidates[request_id] == ["帽子", "帽饰", "穿搭"]

    async with database.transaction() as session:
        [job] = await BatchJobRepository(session).active()
        assert job.submitted_candidates(UUID(request_id)) == ai.request_candidates[request_id]

    # Simulate a filter upgrade and a new worker collecting the persisted request.
    monkeypatch.setattr(SummaryInput, "candidates", lambda self: ["帽饰", "穿搭"])
    ai.results = {
        request_id: Answer(SummaryDecision(redundant_drops=[RedundantDrop(drop_id=0, keep_id=1)]))
    }
    await runner(setup, ai)._poll()

    [event] = await events(database, job_id="s-1", type="job", status="completed")
    assert event["result"]["tags"] == ["帽饰", "穿搭"]


async def test_unchanged_poll_progress_skips_the_write(
    database: Database, workspace: Workspace, monkeypatch
) -> None:
    await accept_summaries(database, "美妆")
    batch = runner(Setup(database, workspace), FakeBatchAi(), flush_after=timedelta(0))
    await batch._pack()
    await batch._poll()

    save = AsyncMock()
    monkeypatch.setattr(BatchJobRepository, "set_progress", save)
    await batch._poll()

    save.assert_not_awaited()


async def test_old_requests_are_flushed_and_oversized_ones_run_in_realtime(
    database: Database, workspace: Workspace
) -> None:
    setup = Setup(database, workspace)
    ai = FakeBatchAi()
    await accept_summaries(database, "美妆", "超长")

    async with batching(setup, ai, max_items=10, flush_after=timedelta(0)):
        await wait_until(submitted(ai))
        await setup.run_until(emitted(database, job_id="s-1", type="job", status="completed"))

    s0 = await load_job(database, "s-0")
    assert [len(requests) for requests in ai.submitted] == [1]
    assert setup.ai.summary_candidates == [["超长"]]
    assert s0.status == JobStatus.PROCESSING


async def test_failed_submission_fails_the_requests_like_any_other_error(
    database: Database, workspace: Workspace
) -> None:
    setup = Setup(database, workspace)
    ai = FakeBatchAi()
    ai.submit_error = RuntimeError("上传请求文件失败")
    await accept_summaries(database, "美妆")

    async with batching(setup, ai, flush_after=timedelta(0)):
        await wait_until(emitted(database, job_id="s-0", type="job", status="failed"))

    assert (await load_job(database, "s-0")).error == "上传请求文件失败"


async def test_requests_of_an_interrupted_submission_are_held_for_review(
    database: Database, workspace: Workspace
) -> None:
    setup = Setup(database, workspace)
    ai = FakeBatchAi()
    ai.gate.clear()
    await accept_summaries(database, "美妆")
    interrupted = asyncio.create_task(runner(setup, ai, flush_after=timedelta(0)).run())
    await asyncio.wait_for(ai.submitting.wait(), 5)
    interrupted.cancel()
    await asyncio.gather(interrupted, return_exceptions=True)

    ai.gate.set()
    async with batching(setup, ai):
        await wait_until(emitted(database, job_id="s-0", type="job", status="needs_review"))

    assert (await load_job(database, "s-0")).error == "提交百炼 Batch 时 Worker 中断"
    assert ai.submitted == []
