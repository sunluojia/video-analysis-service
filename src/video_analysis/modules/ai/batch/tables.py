from sqlalchemy import Column, Index, Integer, String, Table, Uuid, text
from sqlalchemy.dialects.postgresql import JSONB

from video_analysis.core.database.mapping import (
    enum_column,
    mapper_registry,
    metadata,
    reference,
    timestamp,
)
from video_analysis.modules.ai.batch.models import BatchItem, BatchJob
from video_analysis.modules.scheduling.task.models import TaskKind

ai_batch_jobs = Table(
    "ai_batch_jobs",
    metadata,
    Column("id", Uuid, primary_key=True),
    Column("task_kind", enum_column(TaskKind), nullable=False),
    Column("profile_snapshot", JSONB, nullable=False),
    Column("request_count", Integer, nullable=False),
    Column("remote_id", String(256)),
    Column("status", String(32)),
    Column("completed_count", Integer, nullable=False),
    Column("failed_count", Integer, nullable=False),
    Column("created_at", timestamp(), nullable=False),
    Column("finished_at", timestamp()),
    Index("ix_ai_batch_jobs_active", "created_at", postgresql_where=text("finished_at IS NULL")),
)

ai_batch_items = Table(
    "ai_batch_items",
    metadata,
    Column("lease_id", Uuid, primary_key=True),
    Column("batch_job_id", reference("ai_batch_jobs.id"), nullable=False, index=True),
    # 任务可能被取消或重新分析而删除，不设外键。
    Column("task_id", Uuid, nullable=False),
)

mapper_registry.map_imperatively(BatchJob, ai_batch_jobs)
mapper_registry.map_imperatively(BatchItem, ai_batch_items)
