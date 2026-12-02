from collections.abc import Collection
from uuid import UUID

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from video_analysis.core.common.errors import NotFound
from video_analysis.modules.ai.call.models import AiProfile
from video_analysis.modules.ai.config.models import AiModel, AiProvider, AiRoute
from video_analysis.modules.ai.config.tables import ai_models, ai_providers, ai_routes
from video_analysis.modules.ai.prompt.builtin import BUILTIN_PROMPTS
from video_analysis.modules.ai.prompt.models import SystemPrompt
from video_analysis.modules.ai.prompt.tables import ai_prompts
from video_analysis.modules.scheduling.task.models import TaskKind


class CallService:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def profile(self, model_id: UUID, kind: TaskKind) -> AiProfile:
        """同一快照里的模型、供应商和当前提示词。"""
        stmt = (
            select(AiModel, AiProvider, SystemPrompt)
            .select_from(AiModel)
            .join(AiProvider, ai_providers.c.id == ai_models.c.provider_id)
            .outerjoin(SystemPrompt, self._active_prompt(kind))
            .where(ai_models.c.id == model_id)
        )
        row = (await self._session.execute(stmt)).first()
        if row is None:
            raise NotFound(f"AiModel {model_id} 不存在")
        return self._profile(kind, *row)

    async def routed(self, kind: TaskKind) -> AiProfile | None:
        """按当前路由，这类任务会使用的配置；没有配置路由时为 None。"""
        return (await self.routed_many([kind])).get(kind)

    async def routed_many(self, kinds: Collection[TaskKind]) -> dict[TaskKind, AiProfile]:
        stmt = (
            select(AiRoute.kind, AiModel, AiProvider, SystemPrompt)
            .select_from(AiRoute)
            .join(AiModel, ai_models.c.id == ai_routes.c.model_id)
            .join(AiProvider, ai_providers.c.id == ai_models.c.provider_id)
            .outerjoin(SystemPrompt, self._active_prompt(ai_routes.c.kind))
            .where(ai_routes.c.kind.in_(kinds))
        )
        profiles = {}
        for kind, model, provider, prompt in await self._session.execute(stmt):
            if kind not in profiles:
                profiles[kind] = self._profile(kind, model, provider, prompt)
        return profiles

    @staticmethod
    def _active_prompt(kind):
        return and_(ai_prompts.c.kind == kind, ai_prompts.c.active.is_(True))

    @staticmethod
    def _profile(
        kind: TaskKind, model: AiModel, provider: AiProvider, prompt: SystemPrompt | None
    ) -> AiProfile:
        return AiProfile(
            model_id=model.id,
            provider=provider.provider,
            model=model.name,
            base_url=provider.base_url,
            credential_ref=provider.credential_ref,
            params=model.params,
            timeout_seconds=model.timeout_seconds,
            prompt=prompt.content if prompt else BUILTIN_PROMPTS[kind],
            prompt_id=prompt.id if prompt else None,
            prompt_version=prompt.version if prompt else None,
        )
