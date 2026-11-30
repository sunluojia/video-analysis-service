import pytest

from tests.factories import accept, events, load_job, summary_message, video_message
from video_analysis.core.database.engine import Database
from video_analysis.modules.ai.call.repository import CallRepository
from video_analysis.modules.analysis.job.models import JobStatus
from video_analysis.modules.scheduling.task.models import TaskKind
from video_analysis.modules.scheduling.task.repository import TaskRepository


async def stage_kinds(database: Database) -> list[TaskKind]:
    job = await load_job(database)
    async with database.transaction() as session:
        return [task.kind for task in await TaskRepository(session).of_job(job.id)]


async def test_accepted_job_starts_with_fetching_the_video(database: Database) -> None:
    await accept(database, video_message())

    [event] = await events(database)
    assert (event["type"], event["job_id"], event["status"]) == ("job", "j-1", "accepted")
    assert await stage_kinds(database) == [TaskKind.FETCH]


async def test_duplicate_delivery_is_ignored(database: Database) -> None:
    await accept(database, video_message())
    await accept(database, video_message())

    assert len(await events(database)) == 1
    assert await stage_kinds(database) == [TaskKind.FETCH]


async def test_higher_run_restarts_and_older_run_is_ignored(database: Database) -> None:
    await accept(database, video_message())
    await accept(database, video_message(description="新描述", run=3))
    await accept(database, video_message(run=2))

    job = await load_job(database)
    assert (job.run, job.status, job.video.description) == (3, JobStatus.ACCEPTED, "新描述")
    assert [event["run"] for event in await events(database)] == [1, 3]
    assert await stage_kinds(database) == [TaskKind.FETCH]


@pytest.mark.parametrize("ai_batch_mode", [False, True])
async def test_summary_without_candidates_completes_without_queuing_ai(
    database: Database, ai_batch_mode: bool
) -> None:
    message = summary_message("", "其它室内", "makeup", ai_batch_mode=ai_batch_mode)
    await accept(database, message)

    job = await load_job(database, "s-1")
    assert job.inputs == {"videos": [video.model_dump(mode="json") for video in message.videos]}
    assert job.status == JobStatus.COMPLETED
    skipped, completed = await events(database, job_id="s-1")
    assert (skipped["stage"], skipped["status"]) == ("summarize", "skipped")
    assert completed["result"] == {
        "tags": [],
        "videos": [{"job_id": video.job_id, "run": video.run} for video in message.videos],
    }
    async with database.transaction() as session:
        assert await TaskRepository(session).of_job(job.id) == []
        assert await CallRepository(session).of_job(job.id) == []
