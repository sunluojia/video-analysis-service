"""百炼 Batch：把识别和汇总请求写成 JSONL 文件提交，24 小时内取回结果，费用低于实时调用。

每条请求与实时调用相同：同样的系统提示词和输入，强制调用与结果结构同名的工具。
"""

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.utils.function_calling import convert_to_openai_tool
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from video_analysis.integrations.llm.langchain_client import (
    RETRYABLE_STATUS,
    read_frames,
    recognition_text,
    secret,
    summary_text,
)
from video_analysis.modules.ai.call.models import AiProfile, Usage
from video_analysis.modules.analysis.job.results import Recognition, SummaryDecision
from video_analysis.modules.scheduling.execution.ports import (
    Answer,
    BatchProgress,
    InvalidModelOutput,
    Rejected,
    VideoMaterial,
)
from video_analysis.modules.scheduling.task.models import TaskKind

ENDPOINT = "/v1/chat/completions"
LINE_LIMIT = 900 * 1024
"""百炼对单条请求的大小限制。"""
FINISHED = frozenset({"completed", "failed", "expired", "cancelled"})
SCHEMAS: dict[TaskKind, type[BaseModel]] = {
    TaskKind.RECOGNIZE: Recognition,
    TaskKind.SUMMARIZE: SummaryDecision,
}
REQUEST_PARAMS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "stop",
        "max_tokens",
        "max_completion_tokens",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "enable_thinking",
        "thinking_budget",
    }
)
"""模型参数中属于请求体的部分（含 extra_body 里的）；其余是 LangChain 客户端的设置。"""


class BailianBatch:
    async def request(
        self,
        request_id: str,
        profile: AiProfile,
        kind: TaskKind,
        material: VideoMaterial | Sequence[str],
    ) -> bytes | None:
        content: str | list[dict[str, Any]]
        if isinstance(material, VideoMaterial):
            content = [{"type": "text", "text": recognition_text(material)}]
            content += [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame}"}}
                for frame in await read_frames(material)
            ]
        else:
            content = summary_text(material)
        tool = convert_to_openai_tool(SCHEMAS[kind])
        params = profile.model_params
        body = {
            key: value
            for key, value in {**params.get("extra_body", {}), **params}.items()
            if key in REQUEST_PARAMS
        }
        body |= {
            "model": profile.model,
            "messages": [
                {"role": "system", "content": profile.prompt},
                {"role": "user", "content": content},
            ],
            "tools": [tool],
            "tool_choice": {"type": "function", "function": {"name": tool["function"]["name"]}},
        }
        row = {"custom_id": request_id, "method": "POST", "url": ENDPOINT, "body": body}
        line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
        return line if len(line) <= LINE_LIMIT else None

    async def submit(self, profile: AiProfile, requests: bytes) -> str:
        async with _client(profile) as client:
            file = await client.files.create(
                file=("requests.jsonl", requests, "application/jsonl"), purpose="batch"
            )
            batch = await client.batches.create(
                input_file_id=file.id, endpoint=ENDPOINT, completion_window="24h"
            )
        return batch.id

    async def check(self, profile: AiProfile, kind: TaskKind, batch_id: str) -> BatchProgress:
        async with _client(profile) as client:
            batch = await client.batches.retrieve(batch_id)
            counts = batch.request_counts
            completed, failed = (counts.completed, counts.failed) if counts else (0, 0)
            if batch.status not in FINISHED:
                return BatchProgress(batch.status, completed, failed)
            results: dict[str, Answer[Any] | Exception] = {}
            for file_id in (batch.output_file_id, batch.error_file_id):
                if file_id:
                    content = await client.files.content(file_id)
                    for line in content.text.splitlines():
                        row = json.loads(line)
                        results[row["custom_id"]] = _answer(SCHEMAS[kind], row)
        return BatchProgress(batch.status, completed, failed, results)


def _client(profile: AiProfile) -> AsyncOpenAI:
    api_key = secret(profile.credential_ref) if profile.credential_ref else None
    return AsyncOpenAI(api_key=api_key, base_url=profile.base_url)


def _answer(schema: type[BaseModel], row: dict[str, Any]) -> Answer[Any] | Exception:
    """一条结果：模型的回答，或与实时调用同样区分能否重试的错误。"""
    response = row.get("response") or {}
    body = response.get("body") or {}
    status = response.get("status_code")
    if row.get("error") or status != 200:
        error = row.get("error") or body.get("error") or {}
        message = f"百炼 Batch 请求失败（{status}）：{error.get('code')} {error.get('message')}"
        rejected = status is not None and 400 <= status < 500 and status not in RETRYABLE_STATUS
        return Rejected(message) if rejected else RuntimeError(message)
    try:
        arguments = body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        value = schema.model_validate_json(arguments)
    except (KeyError, IndexError, TypeError, ValidationError) as error:
        return InvalidModelOutput(f"百炼 Batch 返回的结果无法解析：{type(error).__name__}")
    if not (usage := body.get("usage")):
        return Answer(value)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return Answer(value, Usage(usage["prompt_tokens"], usage["completion_tokens"], cached))
