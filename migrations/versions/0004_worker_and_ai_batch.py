"""记录领取任务的 Worker；百炼 Batch 异步推理

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-30
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("tasks", sa.Column("worker_id", sa.String(128)))
    for table, column in (
        ("tasks", "ai_batch_fallback"),
        ("ai_calls", "ai_batch"),
        ("batches", "ai_batch_mode"),
    ):
        op.add_column(
            table, sa.Column(column, sa.Boolean, nullable=False, server_default=sa.false())
        )
    op.create_table(
        "ai_batch_jobs",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("task_kind", sa.String(32), nullable=False),
        sa.Column("profile_snapshot", JSONB, nullable=False),
        sa.Column("request_count", sa.Integer, nullable=False),
        sa.Column("remote_id", sa.String(256)),
        sa.Column("status", sa.String(32)),
        sa.Column("completed_count", sa.Integer, nullable=False),
        sa.Column("failed_count", sa.Integer, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
    )
    op.create_index(
        "ix_ai_batch_jobs_active",
        "ai_batch_jobs",
        ["created_at"],
        postgresql_where=sa.text("finished_at IS NULL"),
    )
    op.create_table(
        "ai_batch_items",
        sa.Column("lease_id", sa.Uuid, primary_key=True),
        sa.Column(
            "batch_job_id",
            sa.Uuid,
            sa.ForeignKey("ai_batch_jobs.id", deferrable=True, initially="DEFERRED"),
            nullable=False,
        ),
        sa.Column("task_id", sa.Uuid, nullable=False),
    )
    op.create_index("ix_ai_batch_items_batch_job_id", "ai_batch_items", ["batch_job_id"])


def downgrade() -> None:
    op.drop_table("ai_batch_items")
    op.drop_table("ai_batch_jobs")
    op.drop_column("batches", "ai_batch_mode")
    op.drop_column("ai_calls", "ai_batch")
    op.drop_column("tasks", "ai_batch_fallback")
    op.drop_column("tasks", "worker_id")
