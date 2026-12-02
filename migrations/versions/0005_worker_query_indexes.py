"""Track the indexes already validated in video_analysis.

Revision ID: 0005
Revises: 0004
"""

from alembic import context, op
from sqlalchemy import inspect

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

INDEXES = {
    "idx_opt_jobs_kind_status_inc_id": "jobs (kind, status) INCLUDE (id)",
    "idx_opt_tasks_job_kind_status": "tasks (job_id, kind, status)",
}
LEGACY_INDEX = "idx_opt_ai_batch_items_open_job"


def upgrade() -> None:
    definitions = dict(INDEXES)
    # The deployed 0004 also has two legacy item columns. Fresh 0004 databases use
    # the batch_job_id index instead. Offline SQL targets the tracked 0004 schema.
    if not context.is_offline_mode():
        columns = {
            column["name"] for column in inspect(op.get_bind()).get_columns("ai_batch_items")
        }
        if {"job_id", "finished_at"} <= columns:
            definitions[LEGACY_INDEX] = "ai_batch_items (job_id) WHERE finished_at IS NULL"
    with op.get_context().autocommit_block():
        for name, definition in definitions.items():
            op.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} ON {definition}")


def downgrade() -> None:
    with op.get_context().autocommit_block():
        for name in (LEGACY_INDEX, *reversed(INDEXES)):
            op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
