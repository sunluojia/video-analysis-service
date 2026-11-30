from fastapi import APIRouter, Request

from video_analysis.core.common.clock import utcnow
from video_analysis.core.web.dependencies import DatabaseDep, WorkspaceDep
from video_analysis.modules.ai.batch.repository import BatchJobRepository
from video_analysis.modules.ai.quota.repository import QuotaRepository
from video_analysis.modules.analysis.job.repository import JobRepository
from video_analysis.modules.scheduling.status.schemas import (
    ActiveBatchJob,
    ModelUsage,
    ServiceStatus,
)
from video_analysis.modules.scheduling.task.repository import TaskRepository

router = APIRouter(tags=["运行状态"])


@router.get("/status")
async def get_status(request: Request, db: DatabaseDep, workspace: WorkspaceDep) -> ServiceStatus:
    """任务进度、等待和在途的阶段、各模型额度的占用、在途的百炼 Batch 任务，以及剩余磁盘。"""
    settings = request.app.state.settings
    async with db.transaction() as session:
        quota, tasks = QuotaRepository(session), TaskRepository(session)
        now = utcnow()
        models = [
            ModelUsage(
                model_id=pool.model_id,
                capacity=pool.capacity,
                requests_per_minute=pool.requests_per_minute,
                running=sum((await quota.running(pool)).values()),
                recent_requests=await quota.recent_requests(pool, now),
            )
            for pool in await quota.pools()
        ]
        batch_jobs = [
            ActiveBatchJob(
                id=job.id,
                remote_id=job.remote_id,
                task_kind=job.task_kind,
                model=job.profile.label,
                status=job.status,
                request_count=job.request_count,
                completed_count=job.completed_count,
                failed_count=job.failed_count,
                created_at=job.created_at,
            )
            for job in await BatchJobRepository(session).active()
        ]
        return ServiceStatus(
            instance_id=settings.instance_id,
            version=request.app.version,
            jobs=await JobRepository(session).status_counts(),
            ready=await tasks.ready_counts(now, settings.listen_per_video),
            running=await tasks.running_counts(),
            models=models,
            batch_jobs=batch_jobs,
            free_disk_bytes=workspace.free_bytes(),
        )
