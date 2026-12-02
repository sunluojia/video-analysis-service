"""百炼 Batch 调度：把批量模式批次中的识别和汇总攒成文件提交，轮询到结束后逐条结算。

请求在打包领取时确定模型和提示词，结算走与实时调用相同的保存流程。多个 Worker 中同一时刻
只有一个在做，靠会话级咨询锁选出；网络请求都在事务之外。
"""

import asyncio
import logging
from collections.abc import Collection, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta
from time import perf_counter
from uuid import UUID

from video_analysis.core.common.clock import utcnow
from video_analysis.core.database.engine import Database
from video_analysis.modules.ai.batch.models import BatchItem, BatchJob
from video_analysis.modules.ai.batch.repository import BatchJobRepository
from video_analysis.modules.ai.call.models import BAILIAN_BATCH, AiProfile
from video_analysis.modules.ai.call.service import CallService
from video_analysis.modules.scheduling.execution.pipeline import Pipeline, WorkerLost, describe
from video_analysis.modules.scheduling.execution.ports import Answer, BatchAi, Rejected
from video_analysis.modules.scheduling.execution.telemetry import task_timing
from video_analysis.modules.scheduling.task.models import BATCH_KINDS, TaskKind
from video_analysis.modules.scheduling.task.repository import TaskRepository
from video_analysis.modules.scheduling.task.service import TaskService

log = logging.getLogger(__name__)

LEASE = timedelta(hours=25)
"""百炼在 24 小时内完成；租约多留 1 小时，到期仍没有结果按待核查处理。"""
LOCK_KEY = 174816504


@dataclass(frozen=True)
class BatchLimits:
    max_items: int
    max_bytes: int
    flush_after: timedelta
    poll_interval: timedelta
    max_active: int


class BatchRunner:
    def __init__(
        self,
        database: Database,
        pipeline: Pipeline,
        ai: BatchAi,
        limits: BatchLimits,
        worker_id: str,
    ) -> None:
        self._database = database
        self._pipeline = pipeline
        self._ai = ai
        self._limits = limits
        self._worker_id = worker_id
        self._stop = asyncio.Event()

    async def run(self) -> None:
        while not self._stop.is_set():
            try:
                async with self._database.exclusive(LOCK_KEY) as leading:
                    if leading:
                        await self._poll()
                        await self._pack()
            except Exception as error:
                log.error("百炼 Batch 调度失败，稍后重试", exc_info=error)
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    self._stop.wait(), self._limits.poll_interval.total_seconds()
                )

    def stop(self) -> None:
        """不再提交和轮询；已提交的任务由之后启动的 Worker 继续轮询。"""
        self._stop.set()

    async def _poll(self) -> None:
        async with self._database.transaction() as session:
            jobs = await BatchJobRepository(session).active()
        for job in jobs:
            if self._stop.is_set():
                return
            await self._check(job)

    async def _check(self, job: BatchJob) -> None:
        if job.remote_id is None:
            # 提交由持锁的 Worker 一气完成；轮询时还没有百炼任务 ID，说明上次提交中途退出了，
            # 请求可能已经发出，与实时调用中断一样转待核查。
            await self._settle(job, {}, WorkerLost("提交百炼 Batch 时 Worker 中断"))
            return
        try:
            progress = await self._ai.check(job.profile, job.task_kind, job.remote_id)
        except Exception as error:
            log.warning("查询百炼 Batch %s 失败：%s", job.remote_id, describe(error))
        else:
            counters = (progress.status, progress.completed, progress.failed)
            if counters != (job.status, job.completed_count, job.failed_count):
                async with self._database.transaction() as session:
                    await BatchJobRepository(session).set_progress(job.id, *counters)
            if progress.results is not None:
                missing = RuntimeError(
                    f"百炼 Batch 已结束（{progress.status}），没有这条请求的结果"
                )
                await self._settle(job, progress.results, missing)
                return
        if utcnow() >= job.created_at + LEASE:
            await self._settle(job, {}, TimeoutError("百炼 Batch 超过 24 小时没有结果"))

    async def _settle(
        self, job: BatchJob, results: dict[str, Answer | Exception], missing: Exception
    ) -> None:
        """逐条保存结果；领取后租约已变的任务（被回收、补跑、取消或重新分析）不再保存。"""
        async with self._database.transaction() as session:
            tasks = await BatchJobRepository(session).current_tasks(job.id)
        profile = job.profile
        for task in tasks:
            await self._pipeline.settle(
                task,
                profile,
                results.get(str(task.id), missing),
                batch=job,
            )
        async with self._database.transaction() as session:
            await BatchJobRepository(session).finish(job.id, utcnow())

    async def _pack(self) -> None:
        async with self._database.transaction() as session:
            active = await BatchJobRepository(session).active_count()
            if active >= self._limits.max_active or self._stop.is_set():
                return
            profiles = await CallService(session).routed_many(BATCH_KINDS)
        for kind in BATCH_KINDS:
            if active >= self._limits.max_active or self._stop.is_set():
                return
            profile = profiles.get(kind)
            if profile and profile.params.get(BAILIAN_BATCH) and await self._submit(kind, profile):
                active += 1

    async def _submit(self, kind: TaskKind, profile: AiProfile) -> bool:
        """攒够条数，或最早的请求等得够久，就打包提交；返回是否提交了。"""
        now = utcnow()
        async with self._database.transaction() as session:
            ready = await TaskRepository(session).batch_ready(kind, now, self._limits.max_items)
        if not ready or (
            len(ready) < self._limits.max_items
            and now - ready[0].run_after < self._limits.flush_after
        ):
            return False

        lines: dict[UUID, bytes] = {}
        summary_candidates: dict[UUID, list[str]] = {}
        unpackable = []
        size = 0
        for task in ready:
            try:
                material = await self._pipeline.batch_material(task)
                line = await self._ai.request(str(task.id), profile, kind, material)
            except (OSError, Rejected):
                line = None
            if line is None:
                # 超出单条上限或读不到素材：交给实时调用，由它照常处理或报错。
                unpackable.append(task.id)
            elif size + len(line) > self._limits.max_bytes:
                break
            else:
                lines[task.id] = line
                if isinstance(material, list):
                    summary_candidates[task.id] = material
                size += len(line)

        claimed = await self._claim(
            kind, profile, now, lines.keys(), unpackable, summary_candidates
        )
        if claimed is None:
            return False
        job, task_ids = claimed
        try:
            remote_id = await self._ai.submit(profile, b"".join(lines[id_] for id_ in task_ids))
        except Exception as error:
            log.warning("提交百炼 Batch 失败：%s", describe(error))
            await self._settle(job, {}, error)
            return True
        async with self._database.transaction() as session:
            await BatchJobRepository(session).set_remote_id(job.id, remote_id)
        log.info("已提交百炼 Batch %s（%s，%d 条）", remote_id, kind, len(task_ids))
        return True

    async def _claim(
        self,
        kind: TaskKind,
        profile: AiProfile,
        now: datetime,
        task_ids: Collection[UUID],
        unpackable: Collection[UUID],
        summary_candidates: Mapping[UUID, list[str]],
    ) -> tuple[BatchJob, list[UUID]] | None:
        """领取打好包的任务并登记百炼任务；读素材期间路由变了就放弃这次打包。"""
        started = perf_counter()
        async with self._database.transaction() as session:
            tasks = TaskRepository(session)
            await tasks.fall_back(unpackable)
            claimed = await tasks.claim_batch(kind, now, task_ids)
            if not claimed or await CallService(session).routed(kind) != profile:
                return None
            candidates = (
                {str(task.id): summary_candidates[task.id] for task in claimed}
                if kind == TaskKind.SUMMARIZE
                else {}
            )
            job = BatchJob.of(kind, profile, len(claimed), summary_candidates=candidates)
            repository = BatchJobRepository(session)
            repository.add(job)
            starting = TaskService(session)
            for task in claimed:
                await starting.start(task, now, LEASE, self._worker_id, profile, ai_batch=True)
                repository.add(BatchItem(task.lease_id, job.id, task.id))
        for task in claimed:
            task_timing(task, "batch_claim", started, database=True)
        return job, [task.id for task in claimed]
