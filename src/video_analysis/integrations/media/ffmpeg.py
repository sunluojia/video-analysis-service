"""FFmpeg／FFprobe 子进程。超时由调度层控制，取消时结束子进程。

下载到的素材也可能是爬取端打好的预抽取素材包，这时直接取包里的图片和音频段。
"""

import asyncio
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from video_analysis.integrations.media import bundle
from video_analysis.modules.analysis.job.models import MediaInfo

MAX_VOLUME = re.compile(r"max_volume: (\S+) dB")
DIGITAL_SILENCE_DB = -91.0
"""volumedetect 对全零采样报告的下限；最小的非零采样约为 -90.3 dB。"""
MIN_LISTEN_SECONDS = 2
"""模型拒绝过短的音频，不足 2 秒的尾段不听。"""
COLOR_TAGS = {
    "color_space": "matrix_coefficients",
    "color_primaries": "colour_primaries",
    "color_transfer": "transfer_characteristics",
}
"""ffprobe 的色彩标签，及 h264_metadata／hevc_metadata 中对应的选项。"""


def missing_tools() -> list[str]:
    """PATH 中找不到的 FFmpeg 命令。"""
    return [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]


def not_found(*tools: str) -> str:
    return f"未找到 {'、'.join(tools)}，请在分析服务所在机器安装 FFmpeg 并加入 PATH"


class FfmpegMedia:
    def __init__(self, *, frame_count: int, segment_seconds: int) -> None:
        self.frame_count = frame_count
        self.segment_seconds = segment_seconds

    async def probe(self, source: Path) -> MediaInfo:
        if manifest := await self._manifest(source):
            return MediaInfo(duration=manifest.duration, has_audio=manifest.has_audio)
        output, _ = await _run(
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=codec_type",
            "-of", "json", str(source),
        )  # fmt: skip
        info = json.loads(output)
        streams = {stream["codec_type"] for stream in info.get("streams", [])}
        duration = float(info.get("format", {}).get("duration", 0))
        if "video" not in streams or duration <= 0:
            raise ValueError("不是有效的视频文件")
        return MediaInfo(duration=duration, has_audio="audio" in streams)

    async def extract_frames(self, source: Path, target: Path) -> int:
        """在整段视频上均匀抽取图片，第 k 张约在 k × 时长 ÷ 张数 处。"""
        if await self._manifest(source):
            await asyncio.to_thread(bundle.unpack, source, target)
        else:
            info = await self.probe(source)
            with TemporaryDirectory(dir=source.parent) as scratch:
                video = await _with_valid_colors(source, Path(scratch))
                await _run(
                    "ffmpeg", "-v", "error", "-i", str(video),
                    "-vf", f"fps={self.frame_count / info.duration},scale=-2:'min(720,ih)'",
                    "-frames:v", str(self.frame_count), "-start_number", "0",
                    str(target / "%03d.jpg"),
                )  # fmt: skip
        return len(list(target.glob("*.jpg")))

    async def extract_audio(self, source: Path, target: Path) -> list[int]:
        """切成固定时长的单声道小文件，返回各段在原音轨中的切段序号。

        只有确定是数字静音才跳过，低音量的讲话和音乐照常听音；没测出音量时照常切段，
        音频无法解码时自然得到 0 段。
        """
        if manifest := await self._manifest(source):
            await asyncio.to_thread(bundle.unpack, source, target)
            return manifest.audio_indices
        _, stats = await _run(
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(source),
            "-vn", "-af", "volumedetect", "-f", "null", "-",
        )  # fmt: skip
        volume = MAX_VOLUME.search(stats)
        if volume and float(volume[1]) <= DIGITAL_SILENCE_DB:
            return []
        await _run(
            "ffmpeg", "-v", "error", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
            "-b:a", "48k", "-f", "segment", "-segment_time", str(self.segment_seconds),
            str(target / "%03d.mp3"),
        )  # fmt: skip
        segments = sorted(target.glob("*.mp3"))
        if segments and await _duration(segments[-1]) < MIN_LISTEN_SECONDS:
            segments.pop().unlink()
        return list(range(len(segments)))

    async def _manifest(self, source: Path) -> bundle.Manifest | None:
        """素材包的清单；普通视频返回 None。包的抽帧张数和分段时长须与本服务一致。"""
        manifest = await asyncio.to_thread(bundle.read_manifest, source)
        if manifest and (manifest.frame_count_config, manifest.segment_seconds_config) != (
            self.frame_count,
            self.segment_seconds,
        ):
            raise ValueError("预抽取素材包的抽帧张数或音频分段时长与分析服务的配置不同")
        return manifest


async def _with_valid_colors(source: Path, scratch: Path) -> Path:
    """H.264／HEVC 的色彩标签为保留值时，FFmpeg 的缩放滤镜会直接报错。

    先在压缩流上把保留值改成“未指定”（2），不重新编码；其他视频原样返回。
    """
    output, _ = await _run(
        "ffprobe", "-v", "error", "-select_streams", "V:0",
        "-show_entries", f"stream=codec_name,{','.join(COLOR_TAGS)}", "-of", "json", str(source),
    )  # fmt: skip
    stream = json.loads(output)["streams"][0]
    options = [
        f"{option}=2"
        for tag, option in COLOR_TAGS.items()
        if stream.get(tag) in ("reserved", "reserved0")
    ]
    codec = stream.get("codec_name")
    if not options or codec not in ("h264", "hevc"):
        return source
    fixed = scratch / "source.mp4"
    await _run(
        "ffmpeg", "-v", "error", "-i", str(source), "-map", "0:V:0", "-c", "copy",
        "-bsf:v", f"{codec}_metadata={':'.join(options)}", str(fixed),
    )  # fmt: skip
    return fixed


async def _duration(path: Path) -> float:
    output, _ = await _run(
        "ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)
    )
    return float(output)


async def _run(*args: str) -> tuple[str, str]:
    try:
        process = await asyncio.create_subprocess_exec(
            *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
    except FileNotFoundError:
        raise RuntimeError(not_found(args[0])) from None
    try:
        stdout, stderr = await process.communicate()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    output, errors = stdout.decode(), stderr.decode(errors="replace")
    if process.returncode:
        raise RuntimeError(f"{args[0]} 退出码 {process.returncode}：{errors.strip()[-500:]}")
    return output, errors
