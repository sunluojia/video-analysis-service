import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from tests.factories import accept, configure_ai, emitted, events, load_job, video_message
from tests.modules.scheduling.execution.fakes import Setup
from video_analysis.core.database.engine import Database
from video_analysis.core.storage.workspace import Workspace
from video_analysis.integrations.media import bundle, ffmpeg
from video_analysis.integrations.media.ffmpeg import FfmpegMedia
from video_analysis.modules.analysis.job.models import Material

JPEG = b"\xff\xd8\xff\xd9"


def make_bundle(
    *, has_audio: bool = True, indices: tuple[int, ...] = (0, 2), **fields: Any
) -> bytes:
    """爬取端打的包：1 张图，音频段按发布顺序编号，原始切段序号写在清单里。"""
    manifest = {
        "schema": bundle.SCHEMA,
        "duration": 140.0,
        "has_audio": has_audio,
        "frame_count": 1,
        "frame_count_config": 6,
        "segment_seconds_config": 60,
        "audio_indices": list(indices),
        "original_size": 8000,
        "original_sha256": "f" * 64,
    } | fields
    files = {"manifest.json": json.dumps(manifest).encode(), "frames/000.jpg": JPEG}
    files |= {
        f"audio/{number:03d}.mp3": b"ID3" + bytes([index]) for number, index in enumerate(indices)
    }
    payload = BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, BytesIO(content))
    return payload.getvalue()


@pytest.fixture
def media(monkeypatch: pytest.MonkeyPatch) -> FfmpegMedia:
    """处理素材包不运行 FFmpeg。"""

    async def forbidden(*args: str) -> None:
        raise AssertionError(f"处理素材包时调用了 {args[0]}")

    monkeypatch.setattr(ffmpeg, "_run", forbidden)
    return FfmpegMedia(frame_count=6, segment_seconds=60)


@pytest.mark.parametrize(("has_audio", "indices"), [(True, (0, 2)), (False, ()), (True, ())])
async def test_bundle_replaces_frame_and_audio_extraction(
    database: Database,
    workspace: Workspace,
    media: FfmpegMedia,
    monkeypatch: pytest.MonkeyPatch,
    has_audio: bool,
    indices: tuple[int, ...],
) -> None:
    setup = Setup(database, workspace, media=media)
    payload = make_bundle(has_audio=has_audio, indices=indices)

    async def download(material: Material, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)

    monkeypatch.setattr(setup.materials, "download", download)
    message = video_message()
    message.material.size = len(payload)
    message.material.sha256 = hashlib.sha256(payload).hexdigest()
    await configure_ai(database)
    await accept(database, message)
    await setup.run_until(emitted(database, type="job", status="completed"))

    job = await load_job(database)
    assert workspace.frame(job.id, 0).read_bytes() == JPEG
    [fetched] = await events(database, stage="fetch", status="succeeded")
    assert (fetched["result"]["duration"], fetched["result"]["has_audio"]) == (140.0, has_audio)
    assert len(await events(database, stage="listen", status="succeeded")) == len(indices)
    *_, audio = await events(database, stage="extract_audio")
    if indices:
        segments = audio["result"]["segments"]
        assert [(part["start"], part["end"]) for part in segments] == [(0, 60), (120, 140)]
        assert workspace.segment(job.id, 1).read_bytes() == b"ID3\x02"
    else:
        assert "skip_reason" in audio["result"]


async def test_bundle_made_with_other_settings_is_rejected(
    tmp_path: Path, media: FfmpegMedia
) -> None:
    source = tmp_path / "source"
    source.write_bytes(make_bundle(segment_seconds_config=30))

    with pytest.raises(ValueError, match="配置不同"):
        await media.probe(source)


def test_unknown_bundle_schema_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(make_bundle(schema="video-preextract-v2"))

    with pytest.raises(ValueError, match="video-preextract-v2"):
        bundle.read_manifest(source)


def test_plain_video_is_not_a_bundle(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 600)

    assert bundle.read_manifest(source) is None


def test_unpack_refuses_members_that_leave_the_directory(tmp_path: Path) -> None:
    source = tmp_path / "source"
    payload = BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        info = tarfile.TarInfo("frames/../../outside.jpg")
        info.size = len(JPEG)
        archive.addfile(info, BytesIO(JPEG))
    source.write_bytes(payload.getvalue())
    target = tmp_path / "job" / "frames"
    target.mkdir(parents=True)

    with pytest.raises(tarfile.OutsideDestinationError):
        bundle.unpack(source, target)
    assert not (tmp_path / "outside.jpg").exists()
