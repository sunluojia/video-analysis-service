from datetime import datetime
from uuid import UUID

from sqlalchemy import func, select, update

from video_analysis.core.common.errors import NotFound
from video_analysis.core.database.repository import Repository
from video_analysis.modules.ai.batch.models import BatchJob
from video_analysis.modules.ai.batch.tables import ai_batch_items, ai_batch_jobs
from video_analysis.modules.scheduling.task.models import Task
from video_analysis.modules.scheduling.task.tables import tasks


class BatchJobRepository(Repository):
    async def active(self) -> list[BatchJob]:
        """还没结算完的百炼任务，先提交的在前。"""
        stmt = (
            select(BatchJob)
            .where(ai_batch_jobs.c.finished_at.is_(None))
            .order_by(ai_batch_jobs.c.created_at)
        )
        return list(await self._session.scalars(stmt))

    async def active_count(self) -> int:
        stmt = (
            select(func.count())
            .select_from(ai_batch_jobs)
            .where(ai_batch_jobs.c.finished_at.is_(None))
        )
        return (await self._session.execute(stmt)).scalar_one()

    async def current_tasks(self, batch_job_id: UUID) -> list[Task]:
        """一次读取仍持有打包租约的任务；保存结果时再持锁校验。"""
        items = ai_batch_items.c
        stmt = (
            select(Task)
            .join(
                ai_batch_items, (tasks.c.id == items.task_id) & (tasks.c.lease_id == items.lease_id)
            )
            .where(items.batch_job_id == batch_job_id)
        )
        return list(await self._session.scalars(stmt))

    async def set_progress(
        self, batch_job_id: UUID, status: str, completed: int, failed: int
    ) -> None:
        await self._update(
            batch_job_id, status=status, completed_count=completed, failed_count=failed
        )

    async def set_remote_id(self, batch_job_id: UUID, remote_id: str) -> None:
        await self._update(batch_job_id, remote_id=remote_id)

    async def finish(self, batch_job_id: UUID, now: datetime) -> None:
        await self._update(batch_job_id, finished_at=now)

    async def _update(self, batch_job_id: UUID, **values) -> None:
        stmt = (
            update(ai_batch_jobs)
            .where(ai_batch_jobs.c.id == batch_job_id)
            .values(**values)
            .returning(ai_batch_jobs.c.id)
        )
        if await self._session.scalar(stmt) is None:
            raise NotFound(f"BatchJob {batch_job_id} 不存在")
