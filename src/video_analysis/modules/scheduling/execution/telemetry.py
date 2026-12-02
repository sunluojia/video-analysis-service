import json
import logging
from time import perf_counter

from video_analysis.modules.scheduling.task.models import Task

log = logging.getLogger(__name__)


def task_timing(
    task: Task, phase: str, started: float, *, database: bool = False, outcome: str = "ok"
) -> None:
    fields = {
        "job_id": str(task.job_id),
        "task_id": str(task.id),
        "stage": task.kind.value,
        "phase": phase,
        "outcome": outcome,
        "db_elapsed_ms" if database else "elapsed_ms": round((perf_counter() - started) * 1000, 1),
    }
    log.info("analysis_task %s", json.dumps(fields), extra=fields)
