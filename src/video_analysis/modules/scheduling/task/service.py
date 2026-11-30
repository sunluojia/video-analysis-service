from datetime import datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from video_analysis.core.common.clock import utcnow
from video_analysis.modules.ai.call.models import AiProfile
from video_analysis.modules.ai.call.repository import CallRepository
from video_analysis.modules.analysis.job.models import Job, JobStatus
from video_analysis.modules.analysis.job.repository import JobRepository
from video_analysis.modules.analysis.upstream.service import UpstreamService
from video_analysis.modules.scheduling.task.models import Task, TaskKind, TaskStatus
from video_analysis.modules.scheduling.task.repository import TaskRepository

RETRYABLE = (TaskStatus.FAILED, TaskStatus.NEEDS_REVIEW)
SETTLED = (JobStatus.COMPLETED, JobStatus.CANCELLED)


class TaskService:
    """阶段任务的开始，以及调度中心的人工干预：补跑或取消。重新分析由调度中心投递新一轮任务。

    加锁顺序与执行流程一致：先阶段任务，后分析任务。
    """

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self._jobs = JobRepository(session)
        self._tasks = TaskRepository(session)

    async def start(
        self,
        task: Task,
        now: datetime,
        lease: timedelta,
        worker_id: str,
        profile: AiProfile | None = None,
        *,
        ai_batch: bool = False,
    ) -> None:
        """开始已领取的任务并回传阶段开始；任务的第一个阶段开始时进入处理中。

        AI 任务同时登记调用，在途请求即刻占用模型额度；百炼 Batch 请求不占实时额度。
        """
        task.start(now, lease, worker_id)
        job = await self._jobs.require(Job, task.job_id, lock=True)
        if job.status == JobStatus.ACCEPTED:
            job.start()
        await self._tasks.mark_dispatched(task, now)
        await UpstreamService(self._session).report_task(job, task, now, profile)
        if profile:
            await CallRepository(self._session).start(task, profile, ai_batch=ai_batch)

    async def retry_job(self, job_id: str) -> Job:
        job = await self._jobs.require_external(job_id)
        await self._retry(job)
        return job

    async def retry_batch(self, batch_id: str) -> list[Job]:
        """返回被补跑的任务。"""
        return [job for job in await self._jobs.of_batch(batch_id) if await self._retry(job)]

    async def cancel_job(self, job_id: str) -> Job:
        job = await self._jobs.require_external(job_id)
        await self._cancel(job)
        return job

    async def cancel_batch(self, batch_id: str) -> list[Job]:
        """返回被取消的任务。"""
        return [job for job in await self._jobs.of_batch(batch_id) if await self._cancel(job)]

    async def _retry(self, job: Job) -> bool:
        """从失败或待核查的阶段继续，已完成的阶段不重做。

        抽帧图片和音频段已过保留期清理掉时，从获取视频重新开始，免得拿空图片去识别。
        """
        tasks = await self._tasks.of_job(job.id, lock=True)
        await self._jobs.require(Job, job.id, lock=True)
        stuck = [task for task in tasks if task.status in RETRYABLE]
        if not stuck:
            return False
        if job.artifacts_discarded:
            for task in tasks:
                await self._tasks.delete(task)
            job.prepare_again()
            self._tasks.add(Task(TaskKind.FETCH, job.id))
        else:
            now = utcnow()
            for task in stuck:
                task.retry(now)
        job.reopen()
        return True

    async def _cancel(self, job: Job) -> bool:
        """不再推进，派生文件随后清理；已完成和已取消的任务不变。在途请求的结果会被丢弃。"""
        tasks = await self._tasks.of_job(job.id, lock=True)
        await self._jobs.require(Job, job.id, lock=True)
        if job.status in SETTLED:
            return False
        for task in tasks:
            await self._tasks.delete(task)
        job.cancel(utcnow())
        return True
