from uuid import UUID

from sqlalchemy import select

from video_analysis.core.database.repository import Repository
from video_analysis.modules.ai.batch.models import BatchItem, BatchJob
from video_analysis.modules.ai.batch.tables import ai_batch_jobs


class BatchJobRepository(Repository):
    async def active(self) -> list[BatchJob]:
        """还没结算完的百炼任务，先提交的在前。"""
        stmt = (
            select(BatchJob)
            .where(ai_batch_jobs.c.finished_at.is_(None))
            .order_by(ai_batch_jobs.c.created_at)
        )
        return list(await self._session.scalars(stmt))

    async def items(self, batch_job_id: UUID) -> list[BatchItem]:
        stmt = select(BatchItem).filter_by(batch_job_id=batch_job_id)
        return list(await self._session.scalars(stmt))
