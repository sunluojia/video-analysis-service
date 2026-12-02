"""工作目录：每个任务一个子目录，存放下载的视频、抽帧图片和音频段，多个 Worker 共享。

与爬虫同机部署时还有一个共享素材目录：爬虫把下载好的视频或预抽取包放进去，文件名是 SHA-256，
分析服务开始处理时取走，视频不经调度中心中转。
"""

import asyncio
import logging
import shutil
from pathlib import Path
from uuid import UUID

log = logging.getLogger(__name__)


class Workspace:
    def __init__(self, root: Path, materials: Path | None = None) -> None:
        self._root = root
        self._materials = materials

    def source(self, key: UUID) -> Path:
        return self._root / str(key) / "source"

    def frames(self, key: UUID) -> list[Path]:
        return sorted((self._root / str(key) / "frames").glob("*.jpg"))

    def frame(self, key: UUID, index: int) -> Path:
        """图片按 000.jpg、001.jpg 的顺序命名。"""
        return self._root / str(key) / "frames" / f"{index:03d}.jpg"

    def segment(self, key: UUID, index: int) -> Path:
        """音频段按 000.mp3、001.mp3 的顺序命名。"""
        return self._root / str(key) / "audio" / f"{index:03d}.mp3"

    async def fresh(self, key: UUID, name: str) -> Path:
        """准备一个空目录；重跑时先清掉上次留下的文件。"""
        path = self._root / str(key) / name
        await asyncio.to_thread(_remove, path)
        path.mkdir(parents=True)
        return path

    async def take(self, sha256: str, size: int, target: Path) -> bool:
        """从共享素材目录取走这个文件放到 target；不在或大小不对时返回 False。

        先移到同目录的临时名再改名，target 出现时一定是完整的文件。
        """
        if self._materials is None:
            return False
        moving = target.with_name(f"{target.name}.moving")
        try:
            await asyncio.to_thread(_move, self._materials / sha256, moving)
        except FileNotFoundError:
            return False
        if moving.stat().st_size != size:
            moving.unlink()
            return False
        moving.replace(target)
        return True

    async def discard_source(self, key: UUID) -> None:
        await asyncio.to_thread(self.source(key).unlink, missing_ok=True)

    async def discard(self, key: UUID) -> bool:
        """工作目录已删除或不存在时返回 True；删除失败会记录路径和异常。"""
        return await asyncio.to_thread(_discard, self._root / str(key))

    def free_bytes(self) -> int:
        self._root.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(self._root).free


def _move(source: Path, target: Path) -> None:
    """同一挂载点上只是改名；跨盘时复制后删除源文件。源文件不在时报 FileNotFoundError。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(source, target)


def _remove(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _discard(path: Path) -> bool:
    try:
        shutil.rmtree(path)
    except OSError as error:
        if isinstance(error, FileNotFoundError) and error.filename == str(path):
            return True
        log.warning("清理工作目录失败 path=%s", path, exc_info=True)
        return False
    return True
