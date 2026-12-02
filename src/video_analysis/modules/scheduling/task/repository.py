from collections.abc import Collection, Sequence
from datetime import datetime
from uuid import UUID

from sqlalchemy import ColumnElement, Select, and_, func, or_, select, update
from sqlalchemy.dialects.postgresql import JSONB, aggregate_order_by
from sqlalchemy.orm import aliased

from video_analysis.core.common.errors import NotFound
from video_analysis.core.database.repository import Repository
from video_analysis.modules.analysis.batch.tables import batches
from video_analysis.modules.analysis.job.models import Job, JobKind, JobStatus
from video_analysis.modules.analysis.job.results import Listening
from video_analysis.modules.analysis.job.tables import jobs
from video_analysis.modules.scheduling.task.models import AI_KINDS, Task, TaskKind, TaskStatus
from video_analysis.modules.scheduling.task.tables import tasks

FAIR_ORDER = (batches.c.last_dispatched_at.asc().nulls_first(), tasks.c.run_after)
"""批次之间轮流派发，最久没有派发过的批次优先；同一批次按到达先后。"""


class TaskRepository(Repository):
    async def of_job(
        self, job_id: UUID, *, statuses: Sequence[TaskStatus] = (), lock: bool = False
    ) -> list[Task]:
        stmt = select(Task).filter_by(job_id=job_id).order_by(tasks.c.created_at, tasks.c.segment)
        if statuses:
            stmt = stmt.where(tasks.c.status.in_(statuses))
        if lock:
            stmt = stmt.with_for_update()
        return list(await self._session.scalars(stmt))

    @staticmethod
    def _listening_for(job_id: UUID) -> ColumnElement[bool]:
        return and_(
            tasks.c.job_id == job_id,
            tasks.c.kind == TaskKind.LISTEN,
            tasks.c.status == TaskStatus.SUCCEEDED,
        )

    async def job_with_listening(self, job_id: UUID) -> tuple[Job, list[Listening]]:
        """一次读取分析输入和按分段顺序排列的听音结果。"""
        results = (
            select(func.jsonb_agg(aggregate_order_by(tasks.c.result, tasks.c.segment), type_=JSONB))
            .where(self._listening_for(job_id))
            .scalar_subquery()
        )
        row = (
            await self._session.execute(select(Job, results).where(jobs.c.id == job_id))
        ).one_or_none()
        if row is None:
            raise NotFound(f"Job {job_id} 不存在")
        job, listening = row
        return job, [Listening.model_validate(result) for result in listening or ()]

    async def listened_count(self, job_id: UUID) -> int:
        stmt = select(func.count()).select_from(tasks).where(self._listening_for(job_id))
        return (await self._session.execute(stmt)).scalar_one()

    @classmethod
    def waiting_since_query(
        cls,
        kinds: Collection[TaskKind],
        now: datetime,
        listen_limit: int,
        *,
        batch_kinds: Collection[TaskKind] = (),
    ) -> Select:
        """各类可执行任务中等待最久者的可执行时间。"""
        return (
            cls._realtime(
                cls._executable(
                    select(tasks.c.kind, func.min(tasks.c.run_after).label("waiting_since")),
                    now,
                    listen_limit,
                ),
                batch_kinds,
            )
            .where(tasks.c.kind.in_(kinds))
            .group_by(tasks.c.kind)
        )

    async def ready_counts(
        self, now: datetime, listen_limit: int, *, batch_kinds: Collection[TaskKind] = ()
    ) -> dict[TaskKind, int]:
        """各类可执行、尚未领取的任务数。"""
        stmt = self._realtime(
            self._executable(select(tasks.c.kind, func.count()), now, listen_limit), batch_kinds
        ).group_by(tasks.c.kind)
        return dict((await self._session.execute(stmt)).all())

    async def admission_counts(
        self, now: datetime, listen_limit: int, *, batch_kinds: Collection[TaskKind]
    ) -> tuple[int, int]:
        """一次读出等待模型的工作量和全局处理中视频数。"""
        ready_ai = (
            self._realtime(
                self._executable(select(func.count()).select_from(tasks), now, listen_limit),
                batch_kinds,
            )
            .where(tasks.c.kind.in_(AI_KINDS))
            .correlate(None)
            .scalar_subquery()
        )
        has_ai_task = (
            select(tasks.c.id)
            .where(tasks.c.job_id == jobs.c.id, tasks.c.kind.in_(AI_KINDS))
            .exists()
        )
        stmt = select(ready_ai + func.count().filter(~has_ai_task), func.count()).where(
            jobs.c.kind == JobKind.VIDEO, jobs.c.status == JobStatus.PROCESSING
        )
        waiting, processing = (await self._session.execute(stmt)).one()
        return waiting, processing

    async def running_counts(self) -> dict[TaskKind, int]:
        stmt = (
            select(tasks.c.kind, func.count())
            .where(tasks.c.status == TaskStatus.RUNNING)
            .group_by(tasks.c.kind)
        )
        return dict((await self._session.execute(stmt)).all())

    async def next_task(
        self,
        kinds: Collection[TaskKind],
        now: datetime,
        listen_limit: int,
        *,
        batch_kinds: Collection[TaskKind] = (),
        preferred_kind: TaskKind | None = None,
        job_status: JobStatus | None = None,
    ) -> Task | None:
        """领取一项可执行任务；任务或所属分析记录正在更新时跳过。"""
        order = FAIR_ORDER
        if preferred_kind is not None:
            order = ((tasks.c.kind == preferred_kind).desc(), *order)
        stmt = (
            self._realtime(self._executable(select(Task), now, listen_limit), batch_kinds)
            .where(tasks.c.kind.in_(kinds))
            .order_by(*order)
            .limit(1)
            .with_for_update(of=(tasks, jobs), skip_locked=True)
        )
        if job_status is not None:
            stmt = stmt.where(jobs.c.status == job_status)
        return await self._session.scalar(stmt)

    async def lock_current_with_job(self, claimed: Task) -> tuple[Task, Job] | None:
        """仍持有本次租约时，在同一条语句中依次锁住阶段任务、分析任务。"""
        # 阶段行的锁在内层取得；外层取得分析任务的锁，保持取消和重新分析使用的锁顺序。
        locked = aliased(
            Task,
            select(Task)
            .where(
                tasks.c.id == claimed.id,
                tasks.c.status == TaskStatus.RUNNING,
                tasks.c.lease_id == claimed.lease_id,
            )
            .with_for_update(of=tasks)
            .subquery(),
        )
        stmt = (
            select(locked, Job)
            .join(Job, jobs.c.id == locked.job_id)
            .with_for_update(of=jobs)
            .execution_options(populate_existing=True)
        )
        row = (await self._session.execute(stmt)).one_or_none()
        if row is None:
            return None
        task, job = row
        return task, job

    async def batch_ready(self, kind: TaskKind, now: datetime, limit: int) -> list[Task]:
        """等待百炼 Batch 的可执行任务，先到的在前。"""
        stmt = self._batch_ready(kind, now).limit(limit)
        return list(await self._session.scalars(stmt))

    async def claim_batch(
        self, kind: TaskKind, now: datetime, task_ids: Collection[UUID]
    ) -> list[Task]:
        """领取其中仍在等待百炼 Batch 的任务；其他 Worker 正在领取的行会被跳过。"""
        stmt = (
            self._batch_ready(kind, now)
            .where(tasks.c.id.in_(task_ids))
            .with_for_update(of=tasks, skip_locked=True)
        )
        return list(await self._session.scalars(stmt))

    async def fall_back(self, task_ids: Collection[UUID]) -> None:
        """这些请求打包不了，改由实时调用执行。"""
        if not task_ids:
            return
        await self._session.execute(
            update(tasks).where(tasks.c.id.in_(task_ids)).values(ai_batch_fallback=True)
        )

    @classmethod
    def _batch_ready(cls, kind: TaskKind, now: datetime) -> Select:
        return (
            cls._executable(select(Task), now, listen_limit=1)
            .where(tasks.c.kind == kind, cls._in_batch_mode())
            .order_by(tasks.c.run_after, tasks.c.id)
        )

    @staticmethod
    def _in_batch_mode() -> ColumnElement[bool]:
        return and_(batches.c.ai_batch_mode.is_(True), tasks.c.ai_batch_fallback.is_(False))

    @classmethod
    def _realtime(cls, stmt: Select, batch_kinds: Collection[TaskKind]) -> Select:
        """去掉交给百炼 Batch 的任务。"""
        if not batch_kinds:
            return stmt
        return stmt.where(~and_(tasks.c.kind.in_(batch_kinds), cls._in_batch_mode()))

    async def mark_dispatched(self, task: Task, now: datetime) -> None:
        batch_id = select(jobs.c.batch_id).where(jobs.c.id == task.job_id).scalar_subquery()
        await self._session.execute(
            update(batches).where(batches.c.id == batch_id).values(last_dispatched_at=now)
        )

    async def lock_expired_with_jobs(self, now: datetime, limit: int) -> list[tuple[Task, Job]]:
        """锁住待回收的阶段任务和所属分析记录，跳过正在写回的行。"""
        stmt = (
            select(Task, Job)
            .join(jobs, jobs.c.id == tasks.c.job_id)
            .where(tasks.c.status == TaskStatus.RUNNING, tasks.c.lease_expires_at < now)
            .order_by(tasks.c.lease_expires_at, tasks.c.id)
            .limit(limit)
            .with_for_update(of=(tasks, jobs), skip_locked=True)
        )
        return [(task, job) for task, job in await self._session.execute(stmt)]

    @classmethod
    def _executable(cls, stmt: Select, now: datetime, listen_limit: int) -> Select:
        """执行时间已到、批次未暂停、所属任务未失败的就绪任务。任务只在前置条件满足后创建。"""
        return (
            stmt.join(jobs, jobs.c.id == tasks.c.job_id)
            .join(batches, batches.c.id == jobs.c.batch_id)
            .where(
                tasks.c.status == TaskStatus.READY,
                tasks.c.run_after <= now,
                batches.c.paused.is_(False),
                jobs.c.status != JobStatus.FAILED,
                cls._listen_capacity(listen_limit),
            )
        )

    @staticmethod
    def _listen_capacity(limit: int) -> ColumnElement[bool]:
        """单视频同时听音的数量受限，完成一段再补入下一段。"""
        busy = tasks.alias("busy")
        running = (
            select(func.count())
            .select_from(busy)
            .where(
                busy.c.job_id == tasks.c.job_id,
                busy.c.kind == TaskKind.LISTEN,
                busy.c.status == TaskStatus.RUNNING,
            )
            .scalar_subquery()
        )
        return or_(tasks.c.kind != TaskKind.LISTEN, running < limit)
