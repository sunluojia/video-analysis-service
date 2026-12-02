from collections import defaultdict
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import func, select, true

from video_analysis.core.database.repository import Repository
from video_analysis.modules.ai.call.models import BAILIAN_BATCH
from video_analysis.modules.ai.call.tables import ai_calls
from video_analysis.modules.ai.config.models import AiModel, AiRoute
from video_analysis.modules.ai.config.tables import ai_models, ai_routes
from video_analysis.modules.ai.quota.models import AiPool, AiUsage
from video_analysis.modules.scheduling.task.models import BATCH_KINDS, TaskKind
from video_analysis.modules.scheduling.task.repository import TaskRepository


class QuotaRepository(Repository):
    async def pools(self) -> list[AiPool]:
        """已配置路由的模型额度。"""
        stmt = (
            select(AiModel, AiRoute)
            .join(AiRoute, ai_routes.c.model_id == ai_models.c.id)
            .order_by(ai_models.c.id)
        )
        models: dict[UUID, AiModel] = {}
        shares: dict[UUID, dict[TaskKind, int]] = defaultdict(dict)
        for model, route in await self._session.execute(stmt):
            models[model.id] = model
            shares[model.id][route.kind] = route.share
        return [
            AiPool(
                model.id,
                model.max_concurrency,
                model.requests_per_minute,
                shares[model.id],
                (
                    BATCH_KINDS.intersection(shares[model.id])
                    if model.params.get(BAILIAN_BATCH)
                    else frozenset()
                ),
            )
            for model in models.values()
        ]

    async def lock(self, pool: AiPool) -> None:
        """锁住模型行，使多个 Worker 对同一额度的领取决定依次进行。"""
        await self._session.execute(
            select(ai_models.c.id).where(ai_models.c.id == pool.model_id).with_for_update()
        )

    async def running(self, pool: AiPool) -> dict[TaskKind, int]:
        """各类任务在途的实时请求数；百炼 Batch 请求不占实时额度。"""
        return dict((await self._session.execute(self._running(pool))).all())

    @staticmethod
    def _running(pool: AiPool):
        return (
            select(ai_calls.c.kind, func.count().label("running"))
            .where(
                ai_calls.c.model_id == pool.model_id,
                ai_calls.c.finished_at.is_(None),
                ai_calls.c.ai_batch.is_(False),
            )
            .group_by(ai_calls.c.kind)
        )

    async def recent_requests(self, pool: AiPool, now: datetime) -> int:
        return (await self._session.execute(self._recent_requests(pool, now))).scalar_one()

    @staticmethod
    def _recent_requests(pool: AiPool, now: datetime):
        return (
            select(func.count().label("recent_requests"))
            .select_from(ai_calls)
            .where(
                ai_calls.c.model_id == pool.model_id,
                ai_calls.c.started_at > now - timedelta(minutes=1),
                ai_calls.c.ai_batch.is_(False),
            )
        )

    async def usage(self, pool: AiPool, now: datetime, listen_limit: int) -> AiUsage:
        """额度锁取得后，在同一快照中读在途数、近期请求数与各阶段等待时间。"""
        running = self._running(pool).subquery()
        recent = self._recent_requests(pool, now).subquery()
        waiting = TaskRepository.waiting_since_query(
            pool.shares, now, listen_limit, batch_kinds=pool.batch_kinds
        ).subquery()
        by_kind = running.join(waiting, running.c.kind == waiting.c.kind, full=True)
        stmt = select(
            running.c.kind,
            running.c.running,
            waiting.c.kind,
            waiting.c.waiting_since,
            recent.c.recent_requests,
        ).select_from(recent.outerjoin(by_kind, true()))
        rows = (await self._session.execute(stmt)).all()
        running_counts, waiting_since = {}, {}
        for active_kind, count, waiting_kind, since, _ in rows:
            if active_kind is not None:
                running_counts[active_kind] = count
            if waiting_kind is not None:
                waiting_since[waiting_kind] = since
        return AiUsage(running_counts, rows[0].recent_requests, waiting_since)
