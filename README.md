# 视频分析服务

接收[调度中心](https://github.com/sunluojia/video-scheduler-center)的单视频分析和作者汇总任务，完成下载校验、抽帧、听音、识别和汇总，按阶段回传结果。不提供页面，只提供 API。设计和接口约定见 [docs/architecture.md](docs/architecture.md)。

## 运行角色

| 进程 | 命令 | 职责 |
| --- | --- | --- |
| API | `video-analysis-api` | 本服务的 HTTP 接口，要求服务凭据；启动后向调度中心注册并保持心跳 |
| 任务接收 | `dramatiq video_analysis.entrypoints.consumer:broker` | 从 Redis 队列接收任务并保存 |
| Worker | `video-analysis-worker` | 下载、媒体处理与 AI 调用，投递回传事件，清理过期文件 |

三种进程都可以启动多个；API 和 Worker 需要共享工作目录。

## 本地开发

需要 Python 3.12、PostgreSQL、Redis 和 FFmpeg。

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"
cp .env.example .env
alembic upgrade head
```

在 `.env` 中设置 `VA_SERVICE_TOKEN`（至少 16 位，与调度中心一致，API 和 Worker 启动时需要）、`VA_SCHEDULER_URL` 和 `VA_PUBLIC_URL`。Worker 默认每个视频抽取 6 帧，可通过 `VA_FRAME_COUNT` 调整。

代码按“业务域／模块”组织，例如 `modules/analysis/job/`、`modules/ai/prompt/`，模块内按 `models`、`tables`、`repository`、`service`、`schemas`、`router` 分文件；公共基础在 `core/`，外部系统接入在 `integrations/`。完整结构见设计文档第 6 节。

项目根目录的 `.mcp.json` 连接本机 PyCharm 的 MCP 服务（`http://127.0.0.1:64462/stream`），需要 PyCharm 打开本项目并启用 MCP 服务。

## 测试

```bash
pytest
```

数据库相关测试需要一个独立的测试库，测试会重建其中的表。可以用 Docker 启动一个（映射到 55432，避开本机已有的 PostgreSQL）：

```bash
docker run -d --name video-analysis-test-db -e POSTGRES_USER=video -e POSTGRES_PASSWORD=video -e POSTGRES_DB=video_analysis_test -p 55432:5432 postgres:17
```

```bash
VA_TEST_DATABASE_URL=postgresql+asyncpg://video:video@localhost:55432/video_analysis_test pytest
```

PowerShell 中先执行 `$env:VA_TEST_DATABASE_URL = "postgresql+asyncpg://video:video@localhost:55432/video_analysis_test"`，再运行 `pytest`。之后用 `docker start video-analysis-test-db` 重新启动即可。队列测试使用 Dramatiq 的 StubBroker，不需要 Redis。媒体测试在安装了 FFmpeg 时运行。

## 部署

```bash
docker compose -f deployment/compose.yaml up -d --build
```

compose 自带 PostgreSQL 和 Redis，便于单独运行；和调度中心一起部署时，把 `deployment/compose.yaml` 里的 `VA_REDIS_URL` 改为调度中心使用的 Redis。compose 里写的数据库和 Redis 地址会覆盖 `.env`（`.env` 里是源码运行用的本机地址），改 `.env` 不起作用。API 发布在 8000 端口供调度中心经局域网访问，`VA_PUBLIC_URL` 设为调度中心能访问到的地址。

### PostgreSQL 连接预算

API 和 consumer 默认每进程最多使用 15 个连接（基础池 5，加溢出 10）。worker 的基础池至少为 `VA_THREAD_POOL_SIZE + 6`，加上配置的溢出上限。默认 Compose 各运行一个进程，worker 使用默认 4 个线程，三个进程合计最多 50 个连接。

Computer B 的 Route 1 配置应仅在 `analysis-worker` 的 `environment` 中设置 `VA_DATABASE_POOL_SIZE=22` 和 `VA_DATABASE_MAX_OVERFLOW=10`，共用 `.env` 保持默认。worker 使用 16 个线程时最多 32 个连接，API、consumer 和 worker 各一个进程时合计最多 62 个。增加进程数、容器副本或线程数时，按进程累加池上限，并在 PostgreSQL `max_connections=200` 内给调度中心、迁移和管理连接留出空间。

### 与爬取程序同机部署

爬取程序和分析服务放在同一台服务器、调度中心在别处（例如本地电脑经内网穿透访问）时，让视频只留在服务器上：

1. 两边设置同一个共用素材目录：分析服务 `VA_MATERIAL_DIR`，爬取程序 `VC_MATERIAL_DIR`。爬取程序把视频放进去，只向调度中心报告大小和 SHA-256；分析服务从目录里取走，不经调度中心中转。
2. 爬取程序开启预抽取（`VC_PREEXTRACT_MEDIA=true`）：下载完马上抽帧、切音频、打包，原视频随即删除。
3. 磁盘小时设 `VA_ARTIFACT_RETENTION_HOURS=0`、`VA_FAILED_ARTIFACT_RETENTION_HOURS=168`：分析完成就删图片和音频，失败的留 7 天给补跑复用。

原视频不在了（用完已删或过期清理）时，任务以 `material_missing` 失败，调度中心自动重新下载，不需要人工处理。共用目录、工作目录和爬取程序的下载目录须在同一个挂载点上；用 Docker 时把同一个宿主机目录挂进两个容器，再分别指向其中的子目录。

## 首次使用

经调度中心的 AI 配置页面（或直接调用 `/api/ai/*` 接口）：

1. 添加供应商（LangChain 供应商标识和密钥环境变量名）、模型及其并发额度。
2. 为听音、视频识别、作者汇总配置路由和目标份额。没有路由时不开始新视频。
3. 按需调整各环节的系统提示词；不调整时使用内置提示词。

### 百炼 Prompt Cache

百炼支持隐式缓存的模型会自动尝试复用公共前缀。用 Chat Completions 接口调用支持显式缓存的百炼模型（如 `qwen3.6-plus`、`qwen3.8-flash`，完整列表见 `EXPLICIT_CACHE_MODELS`）时，默认开启显式缓存：系统提示词带 `cache_control`，工具定义随系统提示词参与缓存，业务数据和媒体位于后续消息。要关掉，在调度中心「AI 配置 → 模型 → 编辑」关闭「显式 Prompt Cache」；直接调用配置接口时，在模型的 `params` 顶层设置 `"bailian_explicit_cache": false`。

显式缓存的公共前缀至少需要 1024 个 token，有效期为 5 分钟，命中会续期。创建缓存按输入单价的 125% 计费，命中部分按 10% 计费，适合短时间内反复使用同一版长提示词的任务。[百炼上下文缓存](https://help.aliyun.com/zh/model-studio/context-cache)

每次模型调用的输入、输出和命中缓存的 token 记在 `ai_calls` 里。`GET /api/ai/usage` 按时段、环节和模型汇总调用次数、成败、token、缓存命中和调用总耗时，调度中心的数据看板和「AI 配置 → 模型」的“缓存命中（24 小时）”列都用它。命中率 = 命中的 token ÷ 报告了命中数的调用的输入 token；服务商没报告命中数的调用不计入。Worker 的 `prompt_cache_usage` 日志仍逐条记录模型、结果结构、提示词版本、缓存模式、`prompt_tokens` 和 `cached_tokens`。

### 百炼 Batch 异步推理

百炼 Batch 把请求写成文件提交，24 小时内返回结果，费用低于实时调用。两处都打开才会用：

1. **模型：** 在模型的 `params` 顶层设置 `"bailian_batch": true`，表示这个模型可以走 Batch（模型须支持百炼 Batch，如北京地域的 `qwen3.8-flash`）。
2. **批次：** 调度中心开启批次的「AI 批量模式」，即任务消息里的 `ai_batch_mode`，或之后调用 `PUT /api/batches/{batch_id}/ai-batch-mode`。

这时该批次的视频识别和作者汇总改为攒成文件提交，听音始终实时调用。单条请求超过 900 KiB 或读不到素材的，改由实时调用。开关只影响还没提交的请求，已提交的照常取回结果。

多个 Worker 中同一时刻只有一个负责打包和查询进度（数据库咨询锁），它停了别的 Worker 接手。一个文件只装同一环节、同一模型配置的请求；Batch 请求不占实时模型额度。

| 配置 | 默认值 | 用途 |
| --- | --- | --- |
| `VA_AI_BATCH_MAX_ITEMS` | 300 | 一个文件最多装的请求数，装满即提交 |
| `VA_AI_BATCH_FLUSH_SECONDS` | 120 | 最早的请求等了这么久，没装满也提交 |
| `VA_AI_BATCH_MAX_BYTES` | 80,000,000 | 一个文件的大小上限 |
| `VA_AI_BATCH_POLL_SECONDS` | 25 | 查询百炼任务进度的间隔 |
| `VA_AI_BATCH_MAX_ACTIVE` | 20 | 所有 Worker 合计在途的百炼任务上限 |
| `VA_MEDIA_BACKLOG` | 350 | 处理中视频数的上限，包括等 Batch 结果的视频，只用来保护磁盘 |

`GET /api/status` 的 `batch_jobs` 列出在途的百炼任务及其请求数、完成数和失败数。领取的租约留 25 小时，到期仍没有结果的请求转待核查，由调度中心决定是否补跑。
