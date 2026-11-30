import json
import subprocess
from pathlib import Path

import pytest

from video_analysis.integrations.media.ffmpeg import FfmpegMedia, missing_tools

needs_ffmpeg = pytest.mark.skipif(bool(missing_tools()), reason="需要安装 FFmpeg")


def make_video(path: Path, audio: str, *, duration: float = 5) -> Path:
    """测试画面，audio 为 lavfi 音频滤镜图。"""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi",
         "-i", f"testsrc=duration={duration}:size=320x240:rate=10",
         "-f", "lavfi", "-i", audio, "-shortest", "-f", "mp4", str(path)],
        check=True,
    )  # fmt: skip
    return path


@pytest.fixture
def media() -> FfmpegMedia:
    return FfmpegMedia(frame_count=4, segment_seconds=2)


def empty_dir(path: Path) -> Path:
    path.mkdir()
    return path


@needs_ffmpeg
async def test_prepares_frames_and_audio_segments(media: FfmpegMedia, tmp_path: Path) -> None:
    source = make_video(tmp_path / "source", "sine=frequency=440:duration=5")

    info = await media.probe(source)
    assert info.has_audio
    assert info.duration == pytest.approx(5, abs=0.5)

    frames = empty_dir(tmp_path / "frames")
    assert await media.extract_frames(source, frames) == 4
    assert (frames / "000.jpg").exists()

    audio = empty_dir(tmp_path / "audio")
    assert await media.extract_audio(source, audio) == [0, 1]
    assert sorted(path.name for path in audio.iterdir()) == ["000.mp3", "001.mp3"]


@needs_ffmpeg
@pytest.mark.parametrize(("duration", "indices"), [(5.5, [0, 1]), (4.5, [0])])
async def test_tail_shorter_than_two_seconds_is_not_listened_to(
    tmp_path: Path, duration: float, indices: list[int]
) -> None:
    media = FfmpegMedia(frame_count=4, segment_seconds=3)
    source = make_video(
        tmp_path / "source", f"sine=frequency=440:duration={duration}", duration=duration
    )

    assert await media.extract_audio(source, empty_dir(tmp_path / "audio")) == indices


@needs_ffmpeg
async def test_digital_silence_needs_no_listening(media: FfmpegMedia, tmp_path: Path) -> None:
    source = make_video(tmp_path / "source", "anullsrc=r=16000:cl=mono:duration=5")

    assert await media.extract_audio(source, empty_dir(tmp_path / "audio")) == []


@needs_ffmpeg
async def test_quiet_audio_is_still_listened_to(media: FfmpegMedia, tmp_path: Path) -> None:
    # 峰值约 -68 dB：音量很低，但不是数字静音。
    source = make_video(tmp_path / "source", "sine=frequency=440:duration=5,volume=-50dB")

    assert await media.extract_audio(source, empty_dir(tmp_path / "audio")) == [0, 1]


@needs_ffmpeg
async def test_extracts_frames_from_h264_with_reserved_color_metadata(tmp_path: Path) -> None:
    original, source = tmp_path / "original.mp4", tmp_path / "source"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=duration=4:size=320x240:rate=10",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-f", "mp4", str(original)],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(original), "-c:v", "copy", "-bsf:v",
         "h264_metadata=matrix_coefficients=3:colour_primaries=3:transfer_characteristics=6",
         "-f", "mp4", str(source)],
        check=True,
    )  # fmt: skip
    frames = empty_dir(tmp_path / "frames")

    assert await FfmpegMedia(frame_count=6, segment_seconds=2).extract_frames(source, frames) == 6
    decoded = subprocess.check_output(
        ["ffprobe", "-v", "error", "-f", "image2", "-count_frames", "-show_entries",
         "stream=codec_name,nb_read_frames", "-of", "json", "-i", str(frames / "%03d.jpg")],
    )  # fmt: skip
    assert json.loads(decoded)["streams"] == [{"codec_name": "mjpeg", "nb_read_frames": "6"}]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["frames", "original.mp4", "source"]


@needs_ffmpeg
async def test_rejects_files_without_video(media: FfmpegMedia, tmp_path: Path) -> None:
    broken = tmp_path / "source"
    broken.write_bytes(b"not a video")

    with pytest.raises(RuntimeError):
        await media.probe(broken)


async def test_missing_ffmpeg_says_what_to_install(
    media: FfmpegMedia, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    source = tmp_path / "source"
    source.write_bytes(b"not a bundle")

    assert missing_tools() == ["ffmpeg", "ffprobe"]
    with pytest.raises(RuntimeError) as raised:
        await media.probe(source)
    assert str(raised.value) == "未找到 ffprobe，请在分析服务所在机器安装 FFmpeg 并加入 PATH"
