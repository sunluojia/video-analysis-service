from uuid import uuid4

from tests.factories import accept, configure_ai, video_message
from video_analysis.modules.ai.batch.models import BatchJob
from video_analysis.modules.ai.batch.repository import BatchJobRepository
from video_analysis.modules.ai.call.models import AiProfile
from video_analysis.modules.scheduling.task.models import TaskKind


async def test_status_shows_waiting_work_and_model_capacity(client, database):
    await configure_ai(database, capacity=3)
    await accept(database, video_message())

    status = (await client.get("/api/status")).json()

    assert status["jobs"]["video"] == {"accepted": 1}
    assert status["ready"] == {"fetch": 1}
    assert status["running"] == {}
    [model] = status["models"]
    assert (model["capacity"], model["running"], model["recent_requests"]) == (3, 0, 0)
    assert status["batch_jobs"] == []
    assert status["free_disk_bytes"] > 0


async def test_status_lists_unfinished_bailian_batches(client, database):
    profile = AiProfile(
        model_id=uuid4(),
        provider="openai",
        model="qwen3.8-flash",
        base_url=None,
        credential_ref=None,
        params={},
        timeout_seconds=30,
        prompt="汇总规则",
        prompt_id=None,
        prompt_version=None,
    )
    candidates = {str(uuid4()): ["家居"], str(uuid4()): ["穿搭"]}
    job = BatchJob.of(TaskKind.SUMMARIZE, profile, 2, summary_candidates=candidates)
    job.remote_id, job.status = "batch-1", "in_progress"
    async with database.transaction() as session:
        BatchJobRepository(session).add(job)

    [active] = (await client.get("/api/status")).json()["batch_jobs"]

    assert (active["remote_id"], active["task_kind"], active["status"]) == (
        "batch-1",
        "summarize",
        "in_progress",
    )
    assert (active["model"], active["request_count"]) == (profile.label, 2)
