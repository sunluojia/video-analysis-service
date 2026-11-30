from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Self
from uuid import UUID, uuid4

from pydantic import TypeAdapter

from video_analysis.core.common.clock import utcnow
from video_analysis.modules.ai.call.models import AiProfile
from video_analysis.modules.scheduling.task.models import TaskKind

_PROFILE = TypeAdapter(AiProfile)


@dataclass
class BatchJob:
    """提交给百炼 Batch 的一个请求文件。"""

    task_kind: TaskKind
    profile_snapshot: dict[str, Any]
    """领取时确定的调用配置，结算时照此记录模型和提示词版本。"""
    request_count: int
    id: UUID = field(default_factory=uuid4)
    remote_id: str | None = None
    """百炼的任务 ID；提交成功前为 None。"""
    status: str | None = None
    """百炼报告的状态，如 validating、in_progress、completed。"""
    completed_count: int = 0
    failed_count: int = 0
    created_at: datetime = field(default_factory=utcnow)
    finished_at: datetime | None = None
    """各请求都已结算。"""

    @classmethod
    def of(cls, kind: TaskKind, profile: AiProfile, request_count: int) -> Self:
        return cls(kind, _PROFILE.dump_python(profile, mode="json"), request_count)

    @property
    def profile(self) -> AiProfile:
        return _PROFILE.validate_python(self.profile_snapshot)


@dataclass
class BatchItem:
    """文件中的一条请求，请求 ID 即阶段任务 ID。"""

    lease_id: UUID
    """领取时的租约；任务被回收、补跑、取消或重新分析后，这条结果作废。"""
    batch_job_id: UUID
    task_id: UUID
