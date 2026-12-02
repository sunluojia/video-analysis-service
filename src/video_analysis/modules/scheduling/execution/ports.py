"""执行任务依赖的外部能力。具体实现在 integrations 中，可替换。"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from video_analysis.modules.ai.call.models import AiProfile, Usage
from video_analysis.modules.analysis.job.models import Material, MediaInfo
from video_analysis.modules.analysis.job.results import (
    Listening,
    Recognition,
    SummaryDecision,
)
from video_analysis.modules.scheduling.task.models import TaskKind


class Materials(Protocol):
    async def download(self, material: Material, target: Path) -> None:
        """下载到 target，并按大小和 SHA-256 校验；不一致时报错，已不存在时报 MaterialMissing。"""
        ...


class MaterialMissing(Exception):
    """原视频已不在（用完已删、过期清理或从未上传），重试也取不到，要由调度中心重新下载。"""

    code = "material_missing"


class Media(Protocol):
    """媒体处理。抽帧和切分音频的参数影响分析结果，参与判断结果能否复用。"""

    frame_count: int
    segment_seconds: int

    async def probe(self, source: Path) -> MediaInfo: ...
    async def extract_frames(self, source: Path, target: Path) -> int:
        """在整段视频上均匀抽取图片，写入 target，返回图片数。"""
        ...

    async def extract_audio(self, source: Path, target: Path) -> list[int]:
        """把要听的音频段按 000.mp3 起依次写入 target，返回各段在原音轨中的切段序号；
        数字静音时没有音频段。"""
        ...


@dataclass(frozen=True)
class VideoMaterial:
    frames: list[Path]
    listening: Listening
    description: str
    topics: list[str]


class InvalidModelOutput(ValueError):
    """The provider responded, but its output cannot be parsed or applied."""


class Rejected(Exception):
    """模型接口拒绝了请求本身，如内容审核不通过、音频为空、参数无效；原样重发结果相同，不再重试。"""


@dataclass(frozen=True)
class Answer[T]:
    """模型的回答和这次调用的 token 用量；服务商没有报告用量时为 None。"""

    value: T
    usage: Usage | None = None


class VideoAi(Protocol):
    """请求被拒绝时抛出 Rejected；限流、超时和服务端错误照常抛出，可以重试。"""

    async def listen(self, profile: AiProfile, audio: Path) -> Answer[Listening]: ...
    async def recognize(
        self, profile: AiProfile, material: VideoMaterial
    ) -> Answer[Recognition]: ...
    async def summarize(
        self, profile: AiProfile, candidates: Sequence[str]
    ) -> Answer[SummaryDecision]: ...


@dataclass(frozen=True)
class BatchProgress:
    """百炼 Batch 任务的进度；结束后带上各请求的回答或失败原因，按请求 ID。"""

    status: str
    completed: int
    failed: int
    results: dict[str, Answer[Any] | Exception] | None = None


class BatchAi(Protocol):
    """把识别和汇总请求攒成文件交给百炼 Batch 异步推理，请求与实时调用相同。"""

    async def request(
        self,
        request_id: str,
        profile: AiProfile,
        kind: TaskKind,
        material: VideoMaterial | Sequence[str],
    ) -> bytes | None:
        """一条请求；超出单条大小上限时返回 None，改由实时调用。"""
        ...

    async def submit(self, profile: AiProfile, requests: bytes) -> str:
        """上传请求文件并提交，返回百炼的任务 ID。"""
        ...

    async def check(self, profile: AiProfile, kind: TaskKind, batch_id: str) -> BatchProgress: ...
