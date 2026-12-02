"""用 LangChain 统一调用听音、视频识别和作者汇总。

超时、重试和并发额度由调度层负责，这里组织输入、解析结构化输出，并标出重发也没用的请求。
"""

import asyncio
import base64
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ContentBlock, HumanMessage, SystemMessage
from langchain_core.messages.content import (
    create_audio_block,
    create_image_block,
    create_text_block,
)
from openai import APIStatusError
from pydantic import BaseModel

from video_analysis.modules.ai.call.models import (
    BAILIAN_EXPLICIT_CACHE,
    EXPLICIT_CACHE_MODELS,
    AiProfile,
    Usage,
)
from video_analysis.modules.analysis.job.results import (
    TOPIC_PREFIXES,
    Listening,
    Recognition,
    SummaryDecision,
)
from video_analysis.modules.scheduling.execution.ports import (
    Answer,
    InvalidModelOutput,
    Rejected,
    VideoMaterial,
)

RETRYABLE_STATUS = frozenset({408, 409, 429})
"""与 OpenAI SDK 的重试判断一致：请求超时、冲突、限流和 5xx 重发可能成功，其余 4xx 重发结果相同。"""
log = logging.getLogger(__name__)


class LangChainAi:
    def __init__(self) -> None:
        self._models: dict[tuple, BaseChatModel] = {}

    async def listen(self, profile: AiProfile, audio: Path) -> Answer[Listening]:
        encoded = _base64(await asyncio.to_thread(audio.read_bytes))
        audio_block: ContentBlock | dict[str, Any]
        if _is_bailian_openai(profile):
            # 百炼的 Chat Completions 要求本地音频带完整的 Data URI。
            audio_block = {
                "type": "input_audio",
                "input_audio": {"data": f"data:audio/mp3;base64,{encoded}", "format": "mp3"},
            }
        else:
            audio_block = create_audio_block(base64=encoded, mime_type="audio/mpeg")
        return await self._ask(
            profile, Listening, create_text_block("请分析这段音频。"), audio_block
        )

    async def recognize(self, profile: AiProfile, material: VideoMaterial) -> Answer[Recognition]:
        frames = await read_frames(material)
        images = [create_image_block(base64=data, mime_type="image/jpeg") for data in frames]
        text = create_text_block(recognition_text(material))
        return await self._ask(profile, Recognition, text, *images)

    async def summarize(
        self, profile: AiProfile, candidates: Sequence[str]
    ) -> Answer[SummaryDecision]:
        return await self._ask(
            profile, SummaryDecision, create_text_block(summary_text(candidates))
        )

    async def _ask[T: BaseModel](
        self, profile: AiProfile, schema: type[T], *blocks: ContentBlock | dict[str, Any]
    ) -> Answer[T]:
        # Pydantic 定义字段结构，系统提示词定义业务判断；所选模型需支持工具调用。
        model = self._model(profile).with_structured_output(
            schema, method="function_calling", include_raw=True
        )
        explicit_cache = (
            _is_bailian_openai(profile)
            and profile.model in EXPLICIT_CACHE_MODELS
            and profile.params.get(BAILIAN_EXPLICIT_CACHE) is not False
            and not profile.params.get("use_responses_api")
        )
        system: str | list[str | dict[str, Any]] = profile.prompt
        if explicit_cache:
            # 工具定义随系统提示词参与缓存，各任务的素材都在之后的用户消息中。
            system = [
                {
                    "type": "text",
                    "text": profile.prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        messages = [SystemMessage(system), HumanMessage(content=[dict(b) for b in blocks])]
        try:
            answer = await model.ainvoke(messages)
        except APIStatusError as error:
            if error.status_code < 500 and error.status_code not in RETRYABLE_STATUS:
                raise Rejected(str(error)) from error
            raise
        raw, usage = answer["raw"], None
        if isinstance(raw, AIMessage) and (metadata := raw.usage_metadata):
            usage = Usage(
                input_tokens=metadata["input_tokens"],
                output_tokens=metadata["output_tokens"],
                cached_tokens=metadata.get("input_token_details", {}).get("cache_read"),
            )
            log.info(
                "prompt_cache_usage model=%s schema=%s prompt_version=%s "
                "mode=%s prompt_tokens=%d cached_tokens=%s",
                profile.label,
                schema.__name__,
                profile.prompt_version,
                "explicit" if explicit_cache else "default",
                usage.input_tokens,
                usage.cached_tokens,
            )
        parsed = answer["parsed"]
        try:
            if (error := answer["parsing_error"]) is not None:
                raise error
            if parsed is None:
                raise InvalidModelOutput("模型未返回结构化内容")
            return Answer(schema.model_validate(parsed), usage)
        except Exception as error:
            metadata = raw.response_metadata if isinstance(raw, AIMessage) else {}
            reason = metadata.get("finish_reason") or metadata.get("stop_reason")
            if reason not in (
                None,
                "stop",
                "length",
                "tool_calls",
                "function_call",
                "content_filter",
                "end_turn",
                "tool_use",
                "max_tokens",
            ):
                reason = "other"
            error_type = type(error).__name__
            log.warning(
                "llm_structured_output_failed schema=%s parsed_none=%s tool_calls=%d "
                "invalid_tool_calls=%d finish_reason=%s response_metadata_present=%s error_type=%s",
                schema.__name__,
                parsed is None,
                len(raw.tool_calls) if isinstance(raw, AIMessage) else 0,
                len(raw.invalid_tool_calls) if isinstance(raw, AIMessage) else 0,
                reason,
                bool(metadata),
                error_type,
            )
            raise InvalidModelOutput(f"模型结构化结果无法解析：{error_type}") from error

    def _model(self, profile: AiProfile) -> BaseChatModel:
        options: dict[str, Any] = profile.model_params
        key = (
            profile.provider,
            profile.model,
            profile.base_url,
            profile.credential_ref,
            json.dumps(options, sort_keys=True),
        )
        if key not in self._models:
            options["max_retries"] = 0
            if _is_bailian_openai(profile):
                options.setdefault("stream_usage", True)
            if profile.base_url:
                options["base_url"] = profile.base_url
            if profile.credential_ref:
                options["api_key"] = secret(profile.credential_ref)
            self._models[key] = init_chat_model(
                profile.model, model_provider=profile.provider, **options
            )
        return self._models[key]


def _is_bailian_openai(profile: AiProfile) -> bool:
    if profile.provider != "openai" or not profile.base_url:
        return False
    host = urlsplit(profile.base_url).hostname or ""
    return host.endswith((".maas.aliyuncs.com", ".dashscope.aliyuncs.com")) or host in {
        "dashscope.aliyuncs.com",
        "dashscope-intl.aliyuncs.com",
        "dashscope-us.aliyuncs.com",
    }


def secret(name: str) -> str:
    """模型密钥从环境变量读取，数据库只保存变量名。"""
    value = os.environ.get(name)
    if not value:
        raise LookupError(f"环境变量 {name} 未设置")
    return value


def recognition_text(material: VideoMaterial) -> str:
    """识别请求的文字部分，画面按顺序附在其后。"""
    facts = {
        "发布描述": material.description,
        "发布话题": material.topics,
        "声音类型": material.listening.sounds,
        "讲话文本": material.listening.transcript,
    }
    return (
        f"视频画面共 {len(material.frames)} 张，按时间顺序附后，序号从 0 开始。\n"
        f"{json.dumps(facts, ensure_ascii=False, indent=2)}"
    )


def summary_text(candidates: Sequence[str]) -> str:
    """作者汇总的候选标签，模型按编号决定删减。"""
    rows = [f"{index}: {tag}" for index, tag in enumerate(candidates)]
    topic_ids = [index for index, tag in enumerate(candidates) if tag.startswith(TOPIC_PREFIXES)]
    return "\n".join([*rows, "", f"noise_topic_ids 可用编号（仅限这些）：{topic_ids}"])


async def read_frames(material: VideoMaterial) -> list[str]:
    """按顺序读出画面，Base64 编码。"""
    return await asyncio.to_thread(lambda: [_base64(path.read_bytes()) for path in material.frames])


def _base64(data: bytes) -> str:
    return base64.b64encode(data).decode()
