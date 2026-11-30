"""预抽取素材包：爬取端下载视频时已抽好图片和音频段，打成 tar 代替原视频交给分析服务。

包里有 manifest.json、frames/000.jpg…、audio/000.mp3…，与工作目录中一个任务的布局相同。
"""

import json
import tarfile
from pathlib import Path

from pydantic import BaseModel

SCHEMA = "video-preextract-v1"


class Manifest(BaseModel):
    duration: float
    has_audio: bool
    frame_count_config: int
    segment_seconds_config: int
    audio_indices: list[int]
    """各音频段在原音轨中的切段序号；爬取端丢掉了无法听音的段，序号可能不连续。"""


def read_manifest(source: Path) -> Manifest | None:
    """素材包的清单；普通视频返回 None。"""
    if not tarfile.is_tarfile(source):
        return None
    with tarfile.open(source) as archive:
        data = json.load(archive.extractfile("manifest.json"))
    if data.get("schema") != SCHEMA:
        raise ValueError(f"不支持的预抽取素材包格式：{data.get('schema')}")
    return Manifest.model_validate(data)


def unpack(source: Path, target: Path) -> None:
    """把包里与 target 同名的目录（frames 或 audio）解到 target。"""
    with tarfile.open(source) as archive:
        members = [
            member
            for member in archive.getmembers()
            if member.isfile() and member.name.startswith(f"{target.name}/")
        ]
        archive.extractall(target.parent, members, filter="data")
