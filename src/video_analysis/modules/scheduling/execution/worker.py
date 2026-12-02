"""按阶段调度：持续领取可执行的任务，完成一项就立即寻找下一项。

下载和媒体作业受本进程名额限制；AI 请求受各模型的全局在途额度和速率限制。
新视频按需开始：等待模型的任务不够多时才下载，让模型额度持续用满而磁盘上不堆积素材。
等待前置结果、额度或重试时间的任务只是留在数据库里，不占用协程、线程或连接。
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Collection
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from time import perf_counter
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from video_analysis.core.common.clock import utcnow
from video_analysis.core.database.engine import Database
from video_analysis.core.storage.workspace import Workspace
from video_analysis.modules.ai.call.models import AiProfile
from video_analysis.modules.ai.call.service import CallService
from video_analysis.modules.ai.quota.models import AiPool
from video_analysis.modules.ai.quota.repository import QuotaRepository
from video_analysis.modules.analysis.job.models import JobStatus
from video_analysis.modules.analysis.job.repository import JobRepository
from video_analysis.modules.scheduling.execution.pipeline import Pipeline
from video_analysis.modules.scheduling.execution.telemetry import task_timing
from video_analysis.modules.scheduling.task.models import MEDIA_KINDS, Task, TaskKind
from video_analysis.modules.scheduling.task.repository import TaskRepository
from video_analysis.modules.scheduling.task.service import TaskService

log = logging.getLogger(__name__)

LEASE_GRACE = timedelta(minutes=1)
FETCH_KINDS = frozenset({TaskKind.FETCH})
CLAIM_ROUNDS = 16


@dataclass(frozen=True)
class WorkerLimits:
    download_slots: int
    """本进程同时下载的视频数。"""
    media_slots: int
    """本进程同时运行的 FFmpeg 作业数。"""
    admission_factor: float
    """等待模型的任务数低于模型并发额度之和的这个倍数时，开始新视频。"""
    media_backlog: int
    """全局处理中视频数的上限，只用来保护磁盘。"""
    min_free_bytes: int
    listen_per_video: int
    media_timeout: timedelta
    poll_interval: float
    cleanup_interval: float = 5


class Worker:
    def __init__(
        self,
        database: Database,
        pipeline: Pipeline,
        workspace: Workspace,
        limits: WorkerLimits,
        worker_id: str,
    ) -> None:
        self._database = database
        self._pipeline = pipeline
        self._workspace = workspace
        self._limits = limits
        self._worker_id = worker_id
        self._jobs: dict[asyncio.Task, TaskKind] = {}
        self._wake = asyncio.Event()
        self._stopped = asyncio.Event()
        self._media_order = sorted(MEDIA_KINDS)
        self._ai_recent: dict[UUID, tuple[TaskKind, ...]] = {}

    async def run(self) -> None:
        async with asyncio.TaskGroup() as maintenance:
            maintenance.create_task(self._maintain(self._pipeline.recover_expired))
            maintenance.create_task(self._maintain(self._pipeline.discard_expired))
            while not self._stopped.is_set():
                self._wake.clear()
                try:
                    await self._dispatch()
                except Exception as error:
                    log.error("调度失败，稍后重试", exc_info=error)
                with suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), self._limits.poll_interval)
            await asyncio.gather(*self._jobs, return_exceptions=True)

    async def _maintain(self, operation: Callable[[], Awaitable[None]]) -> None:
        while not self._stopped.is_set():
            try:
                await operation()
            except Exception:
                log.exception("调度清理失败，稍后重试 %s", operation)
            with suppress(TimeoutError):
                await asyncio.wait_for(self._stopped.wait(), self._limits.cleanup_interval)

    def stop(self) -> None:
        """停止领取新任务，等已开始的任务结束后退出。"""
        self._stopped.set()
        self._wake.set()

    async def _dispatch(self) -> None:
        async with self._database.transaction() as session:
            pools = await QuotaRepository(session).pools()
        self._ai_recent = {pool.model_id: self._ai_recent.get(pool.model_id, ()) for pool in pools}
        active_pools = pools
        media = fetch = True
        # 每轮每个模型、媒体和下载最多领取一项。空队列或额度已满时，下次唤醒再试。
        for _ in range(CLAIM_ROUNDS):
            next_pools = []
            for pool in active_pools:
                if self._stopped.is_set():
                    return
                if claim := await self._claim_ai(pool):
                    self._start(*claim)
                    next_pools.append(pool)
            active_pools = next_pools

            if self._stopped.is_set():
                return
            if media and self._running(MEDIA_KINDS) < self._limits.media_slots:
                task = await self._claim_media()
                media = task is not None
                if task is not None:
                    self._start(task)
            else:
                media = False

            if self._stopped.is_set():
                return
            if fetch and self._running(FETCH_KINDS) < self._limits.download_slots:
                task = await self._claim_fetch(pools)
                fetch = task is not None
                if task is not None:
                    self._start(task)
            else:
                fetch = False

            if not (active_pools or media or fetch):
                return
        self._wake.set()

    async def _claim_fetch(self, pools: Collection[AiPool]) -> Task | None:
        """先领取已处理中视频的下载重试，再按全局准入上限开始新视频。"""
        started = perf_counter()
        if self._workspace.free_bytes() < self._limits.min_free_bytes:
            return None
        async with self._database.transaction() as session:
            now = utcnow()
            tasks = TaskRepository(session)
            task = await tasks.next_task(
                FETCH_KINDS, now, self._limits.listen_per_video, job_status=JobStatus.PROCESSING
            )
            if task is None:
                await JobRepository(session).lock_admission()
                now = utcnow()
                if await self._admits(session, pools, now):
                    task = await tasks.next_task(
                        FETCH_KINDS,
                        now,
                        self._limits.listen_per_video,
                        job_status=JobStatus.ACCEPTED,
                    )
            if task:
                await self._begin(session, task, now, self._limits.media_timeout)
        if task:
            task_timing(task, "claim", started, database=True)
        return task

    async def _admits(
        self, session: AsyncSession, pools: Collection[AiPool], now: datetime
    ) -> bool:
        """等待模型的工作不足以填满额度时备料，并限制处理中视频总数。

        等待模型的工作包括可执行的 AI 任务，以及正在下载和抽取、即将产生 AI 任务的视频。
        """
        tasks = TaskRepository(session)
        batch_kinds = {kind for pool in pools for kind in pool.batch_kinds}
        waiting, processing = await tasks.admission_counts(
            now, self._limits.listen_per_video, batch_kinds=batch_kinds
        )
        capacity = sum(pool.capacity for pool in pools)
        return (
            waiting < self._limits.admission_factor * capacity
            and processing < self._limits.media_backlog
        )

    async def _claim_media(self) -> Task | None:
        started = perf_counter()
        async with self._database.transaction() as session:
            now = utcnow()
            task = await TaskRepository(session).next_task(
                MEDIA_KINDS, now, self._limits.listen_per_video, preferred_kind=self._media_order[0]
            )
            if task is None:
                return None
            await self._begin(session, task, now, self._limits.media_timeout)
        self._media_order.remove(task.kind)
        self._media_order.append(task.kind)
        task_timing(task, "claim", started, database=True)
        return task

    async def _claim_ai(self, pool: AiPool) -> tuple[Task, AiProfile] | None:
        """锁住模型额度后按目标份额选择任务类型，多个 Worker 的领取决定依次进行。

        本次请求的模型、提示词和超时在领取时确定，之后切换路由不影响已领取的任务。
        """
        started = perf_counter()
        async with self._database.transaction() as session:
            quota, tasks = QuotaRepository(session), TaskRepository(session)
            listen_limit = self._limits.listen_per_video
            await quota.lock(pool)
            now = utcnow()
            usage = await quota.usage(pool, now, listen_limit)
            recent = self._ai_recent[pool.model_id]
            while kind := pool.choose(usage, now, recent=recent):
                task = await tasks.next_task(
                    [kind], now, listen_limit, batch_kinds=pool.batch_kinds
                )
                if task is not None:
                    profile = await CallService(session).profile(pool.model_id, kind)
                    timeout = timedelta(seconds=profile.timeout_seconds)
                    await self._begin(session, task, now, timeout, profile)
                    break
                # 等待快照中的任务可能已被其他事务锁定或取走，继续尝试其他阶段。
                usage = replace(
                    usage,
                    waiting_since={
                        other: since
                        for other, since in usage.waiting_since.items()
                        if other != kind
                    },
                )
            else:
                return None
        self._ai_recent[pool.model_id] = (*(other for other in recent if other != kind), kind)
        task_timing(task, "claim", started, database=True)
        return task, profile

    async def _begin(
        self,
        session: AsyncSession,
        task: Task,
        now: datetime,
        timeout: timedelta,
        profile: AiProfile | None = None,
    ) -> None:
        await TaskService(session).start(task, now, timeout + LEASE_GRACE, self._worker_id, profile)

    def _start(self, task: Task, profile: AiProfile | None = None) -> None:
        job = asyncio.create_task(self._pipeline.run(task, profile))
        self._jobs[job] = task.kind
        job.add_done_callback(self._finished)

    def _finished(self, job: asyncio.Task) -> None:
        del self._jobs[job]
        if not job.cancelled() and job.exception():
            log.error("保存任务结果失败，租约到期后回收", exc_info=job.exception())
        self._wake.set()

    def _running(self, kinds: Collection[TaskKind]) -> int:
        return sum(kind in kinds for kind in self._jobs.values())
