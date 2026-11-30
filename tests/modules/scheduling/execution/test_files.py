"""VPS 上文件的去留：共享目录取件、抽完删原视频、图片和音频按结果保留、原视频不在时重新下载。"""

import hashlib
from datetime import timedelta
from pathlib import Path

import pytest

from tests.factories import CONTENT, accept, configure_ai, emitted, events, load_job, video_message
from tests.modules.scheduling.execution.fakes import FakeAi, FakeMedia, Setup, wait_until
from video_analysis.core.database.engine import Database
from video_analysis.core.storage.workspace import Workspace
from video_analysis.modules.scheduling.task.models import RetryPolicy
from video_analysis.modules.scheduling.task.service import TaskService

COMPLETED = {"type": "job", "status": "completed"}


@pytest.mark.parametrize(("content", "downloads"), [(CONTENT, 0), (b"truncated", 1)])
async def test_video_in_the_shared_directory_is_taken_instead_of_downloaded(
    database: Database, tmp_path: Path, content: bytes, downloads: int
) -> None:
    shared = tmp_path / "materials"
    shared.mkdir()
    dropped = shared / hashlib.sha256(CONTENT).hexdigest()
    dropped.write_bytes(content)
    setup = Setup(database, Workspace(tmp_path / "work", shared))
    await configure_ai(database)
    await accept(database, video_message())

    await setup.run_until(emitted(database, **COMPLETED))

    assert setup.materials.downloads == downloads
    assert not dropped.exists()


async def test_source_is_removed_once_frames_and_audio_are_ready(
    database: Database, workspace: Workspace
) -> None:
    setup = Setup(database, workspace)
    setup.ai.gate.clear()
    await configure_ai(database)
    await accept(database, video_message())
    job = await load_job(database)

    async def extracted() -> bool:
        stages = {event["stage"] for event in await events(database, status="succeeded")}
        return {"extract_frames", "extract_audio"} <= stages

    async with setup.running():
        await wait_until(extracted)
        assert not workspace.source(job.id).exists()
        assert len(workspace.frames(job.id)) == 3


async def test_failed_job_keeps_its_files_so_a_retry_reuses_them(
    database: Database, workspace: Workspace
) -> None:
    setup = Setup(
        database,
        workspace,
        ai=FakeAi(rejected={"美妆"}),
        media=FakeMedia(segments=0),
        retention=timedelta(0),
        failed_retention=timedelta(hours=1),
    )
    await configure_ai(database)
    await accept(database, video_message())
    await setup.run_until(emitted(database, type="job", status="failed"))
    await setup.pipeline.discard_expired()
    job = await load_job(database)
    assert len(workspace.frames(job.id)) == 3

    setup.ai.rejected.clear()
    async with database.transaction() as session:
        await TaskService(session).retry_job("j-1")
    await setup.run_until(emitted(database, **COMPLETED))

    assert setup.materials.downloads == 1
    assert len(await events(database, stage="extract_frames", status="succeeded")) == 1
    await setup.pipeline.discard_expired()
    assert workspace.frames(job.id) == []


async def test_missing_video_fails_at_once_and_asks_for_a_new_download(
    database: Database, workspace: Workspace
) -> None:
    setup = Setup(database, workspace, retry=RetryPolicy(max_attempts=3))
    setup.materials.missing = True
    await configure_ai(database)
    await accept(database, video_message())

    await setup.run_until(emitted(database, type="job", status="failed"))

    [failed] = await events(database, type="job", status="failed")
    assert (failed["error"], failed["error_code"]) == (
        "原视频已不在，需要重新下载",
        "material_missing",
    )
    assert setup.materials.downloads == 1


async def test_shared_file_with_the_wrong_size_is_left_to_the_download(tmp_path: Path) -> None:
    shared = tmp_path / "materials"
    shared.mkdir()
    (shared / "abc").write_bytes(b"12345")
    workspace = Workspace(tmp_path / "work", shared)
    target = tmp_path / "work" / "job" / "source"

    assert not await workspace.take("missing", 5, target)
    assert not await workspace.take("abc", 4, target)
    assert not target.exists()
    assert list(shared.iterdir()) == []
