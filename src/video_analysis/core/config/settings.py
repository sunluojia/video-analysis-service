import socket
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """进程运行配置，读取 VA_ 前缀的环境变量或 .env；每个进程只读取自己需要的部分。

    AI 供应商、模型、额度和提示词通过接口配置，保存在数据库中。
    """

    model_config = SettingsConfigDict(env_prefix="VA_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://video:video@localhost:5432/video_analysis"
    database_pool_size: int = Field(default=5, gt=0)
    """每个进程自己的基础池大小；增大 Worker 池时可单独设置 Worker 的配置。"""
    database_max_overflow: int = Field(default=10, ge=0)
    redis_url: str = "redis://localhost:6379/0"
    queue_namespace: str = "dramatiq"
    """与调度中心使用同一个 Redis 和命名空间。"""
    task_queue: str = "analysis.tasks"
    event_queue: str = "analysis.events"
    event_actor: str = "analysis_event"
    """调度中心接收事件的处理器名。"""
    log_level: str = "INFO"


class ServiceSettings(Settings):
    """与调度中心互相调用、使用工作目录的进程：API 和 Worker。"""

    scheduler_url: str = "http://localhost:8080"
    service_token: SecretStr = Field(min_length=16)
    """两个服务之间互相调用的服务凭据。"""
    work_root: Path = Path("data/work")
    """下载的视频、抽帧图片和音频段，Worker 与 API 共享。"""
    listen_per_video: int = 2


class WorkerSettings(ServiceSettings):
    worker_id: str = Field(default_factory=socket.gethostname, max_length=128)
    """本 Worker 的标识，随阶段事件回传，供调度中心排查；默认主机名。"""
    material_dir: Path | None = None
    """与爬虫同机部署时的共享素材目录，爬虫放入下载好的视频或预抽取包，文件名是 SHA-256。
    设置后先从这里取，不经调度中心中转；须与工作目录在同一个挂载点上，取走时才只是改名。"""
    artifact_retention_hours: float = 72
    """分析完成后，抽帧图片和音频段再保留多久；设为 0 即完成就删。"""
    failed_artifact_retention_hours: float = 72
    """分析失败或待核查时，抽帧图片和音频段保留多久；期间补跑直接复用，过期后从获取视频重来。"""
    download_slots: int = 4
    media_slots: int = 4
    admission_factor: float = 2
    """等待模型的工作低于模型并发额度之和的这个倍数时，开始新视频。"""
    media_backlog: int = 350
    """处理中视频数的上限，包括等待百炼 Batch 结果的视频，只用来保护磁盘。"""
    min_free_disk_gb: float = 10
    media_timeout_seconds: float = 300
    frame_count: int = 6
    audio_segment_seconds: int = 60
    thread_pool_size: int = Field(default=4, gt=0)
    cleanup_interval_seconds: float = Field(default=5, gt=0, allow_inf_nan=False)
    poll_interval_seconds: float = 1
    max_attempts: int = 3
    retry_delay_seconds: float = 30
    parse_retry_delay_seconds: float = 4
    ai_batch_max_items: int = 300
    """一个百炼 Batch 文件最多装的请求数，装满即提交。"""
    ai_batch_max_bytes: int = 80_000_000
    """一个百炼 Batch 文件的大小上限。"""
    ai_batch_flush_seconds: float = 120
    """最早的请求等了这么久，文件没装满也提交。"""
    ai_batch_poll_seconds: float = 25
    ai_batch_max_active: int = 20
    """所有 Worker 合计在途的百炼 Batch 任务上限。"""

    @property
    def worker_database_pool_size(self) -> int:
        """为调度、清理、Batch 和事件投递留出额外连接。"""
        return max(self.database_pool_size, self.thread_pool_size + 6)


class ApiSettings(ServiceSettings):
    api_host: str = "127.0.0.1"
    """默认只监听本机；部署时改为 0.0.0.0，供调度中心经局域网访问。"""
    api_port: int = 8000
    instance_id: str = Field(default_factory=socket.gethostname)
    public_url: str = "http://localhost:8000"
    """调度中心访问本服务的地址，注册时上报。"""
    heartbeat_seconds: float = 15
