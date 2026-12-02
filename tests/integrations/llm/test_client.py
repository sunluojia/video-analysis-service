import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from langchain_openai import ChatOpenAI
from openai import InternalServerError, RateLimitError
from pydantic import SecretStr

from video_analysis.integrations.llm import langchain_client
from video_analysis.integrations.llm.langchain_client import LangChainAi
from video_analysis.modules.ai.call.models import BAILIAN_EXPLICIT_CACHE, AiProfile, Usage
from video_analysis.modules.analysis.job.results import Listening, SummaryDecision
from video_analysis.modules.scheduling.execution.ports import (
    Answer,
    InvalidModelOutput,
    Rejected,
    VideoMaterial,
)


def listen_profile(base_url: str) -> AiProfile:
    return AiProfile(
        model_id=uuid4(),
        provider="openai",
        model="test-model",
        base_url=base_url,
        credential_ref=None,
        params={},
        timeout_seconds=30,
        prompt="分析音频",
        prompt_id=None,
        prompt_version=None,
    )


async def test_summary_sends_numbered_candidates_and_reads_the_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = listen_profile("http://test/v1")

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        message = payload["messages"][-1]
        assert message["role"] == "user"
        [block] = message["content"]
        assert (block["type"], block["text"]) == (
            "text",
            "0: 动物出镜\n1: #推荐\n\nnoise_topic_ids 可用编号（仅限这些）：[1]",
        )
        tool = payload["tools"][0]["function"]
        assert tool["name"] == "SummaryDecision"
        assert set(tool["parameters"]["properties"]) == {"redundant_drops", "noise_topic_ids"}
        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": tool["name"], "arguments": '{"noise_topic_ids":[1]}'},
        }
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "tool_calls": [tool_call]},
                    }
                ],
            },
        )

    client = LangChainAi()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        model = ChatOpenAI(
            model=profile.model,
            api_key=SecretStr("test-key"),
            base_url=profile.base_url,
            http_async_client=http_client,
        )
        monkeypatch.setattr(client, "_model", lambda _: model)
        answer = await client.summarize(profile, ["动物出镜", "#推荐"])

    assert answer == Answer(SummaryDecision(noise_topic_ids=[1]))


@pytest.mark.parametrize(
    ("base_url", "data", "audio_format"),
    [
        (
            "https://ws-example.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
            "data:audio/mp3;base64,SUQz",
            "mp3",
        ),
        ("http://127.0.0.1:8095/v1", "SUQz", "mpeg"),
    ],
)
async def test_listen_sends_the_audio_format_expected_by_each_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, base_url: str, data: str, audio_format: str
) -> None:
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"ID3")
    profile = replace(
        listen_profile(base_url),
        model="qwen3.8-omni-flash",
        params={BAILIAN_EXPLICIT_CACHE: True},
    )

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.path.endswith("/chat/completions")
        assert payload["messages"][0] == {"role": "system", "content": profile.prompt}
        assert payload["messages"][-1]["content"][-1] == {
            "type": "input_audio",
            "input_audio": {"data": data, "format": audio_format},
        }
        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "Listening",
                "arguments": '{"sounds":["speech"],"transcript":"你好"}',
            },
        }
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "tool_calls": [tool_call]},
                    }
                ],
            },
        )

    client = LangChainAi()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        model = ChatOpenAI(
            model=profile.model,
            api_key=SecretStr("test-key"),
            base_url=base_url,
            http_async_client=http_client,
            max_retries=0,
        )
        monkeypatch.setattr(client, "_model", lambda _: model)
        result = (await client.listen(profile, audio)).value

    assert result.transcript == "你好"


@pytest.mark.parametrize("explicit_cache", [False, True], ids=["switched-off", "default"])
async def test_bailian_uses_a_stable_prefix_and_reports_stream_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    explicit_cache: bool,
) -> None:
    profile = replace(
        listen_profile("https://dashscope.aliyuncs.com/compatible-mode/v1"),
        model="qwen3.8-flash",
        params={"streaming": True}
        if explicit_cache
        else {BAILIAN_EXPLICIT_CACHE: False, "streaming": True},
        prompt="固定的识别规则和标签词典",
        prompt_version=3,
    )
    assert profile.fingerprint == replace(profile, params={"streaming": True}).fingerprint
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/compatible-mode/v1/chat/completions"
        payload = json.loads(request.content)
        assert BAILIAN_EXPLICIT_CACHE not in payload
        assert payload["stream_options"] == {"include_usage": True}
        calls.append(payload)
        tool_call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "Recognition",
                "arguments": '{"tags":[],"people":{},"summary":"识别完成"}',
            },
        }
        usage = {
            "prompt_tokens": 3200,
            "completion_tokens": 20,
            "total_tokens": 3220,
            "prompt_tokens_details": {"cached_tokens": 0 if len(calls) == 1 else 2048},
        }
        chunks: list[dict[str, object]] = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "tool_calls": [tool_call]},
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            {"choices": [], "usage": usage},
        ]
        metadata = {"id": "test", "model": profile.model, "object": "chat.completion.chunk"}
        body = "".join(f"data: {json.dumps(metadata | chunk)}\n\n" for chunk in chunks)
        return httpx.Response(
            200, text=body + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"}
        )

    caplog.set_level(logging.INFO, logger=langchain_client.__name__)
    client = LangChainAi()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:

        def init_model(model: str, *, model_provider: str, **options: Any) -> ChatOpenAI:
            return ChatOpenAI(
                model=model, api_key=SecretStr("test-key"), http_async_client=http_client, **options
            )

        monkeypatch.setattr(langchain_client, "init_chat_model", init_model)
        answers = []
        for index in range(2):
            frame = tmp_path / f"{index}.jpg"
            frame.write_bytes(f"frame {index}".encode())
            video = VideoMaterial([frame], Listening(sounds=[]), f"视频 {index}", [])
            answers.append(await client.recognize(profile, video))

    assert [answer.value.summary for answer in answers] == ["识别完成"] * 2
    assert [answer.usage for answer in answers] == [Usage(3200, 20, 0), Usage(3200, 20, 2048)]
    first, second = calls
    expected_content = (
        [{"type": "text", "text": profile.prompt, "cache_control": {"type": "ephemeral"}}]
        if explicit_cache
        else profile.prompt
    )
    assert first["messages"][0] == second["messages"][0]
    assert first["messages"][0] == {"role": "system", "content": expected_content}
    assert json.dumps(first["tools"]) == json.dumps(second["tools"])
    assert first["messages"][1] != second["messages"][1]
    assert all("cache_control" not in block for block in second["messages"][1]["content"])
    mode = "explicit" if explicit_cache else "default"
    assert f"prompt_version=3 mode={mode} prompt_tokens=3200 cached_tokens=0" in caplog.text
    assert f"prompt_version=3 mode={mode} prompt_tokens=3200 cached_tokens=2048" in caplog.text


@pytest.mark.parametrize(
    ("status", "error"),
    [(400, Rejected), (401, Rejected), (429, RateLimitError), (503, InternalServerError)],
)
async def test_only_requests_the_model_refuses_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, error: type[Exception]
) -> None:
    """内容审核、空音频这类 4xx 重发结果相同；限流和服务端错误可以稍后重发。"""
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"ID3")
    profile = listen_profile("http://127.0.0.1:8095/v1")
    body = {"error": {"message": "The audio is empty", "type": "invalid_request_error"}}
    transport = httpx.MockTransport(lambda _: httpx.Response(status, json=body))
    client = LangChainAi()
    async with httpx.AsyncClient(transport=transport) as http_client:
        model = ChatOpenAI(
            model=profile.model,
            api_key=SecretStr("test-key"),
            base_url=profile.base_url,
            http_async_client=http_client,
            max_retries=0,
        )
        monkeypatch.setattr(client, "_model", lambda _: model)
        with pytest.raises(error, match="The audio is empty"):
            await client.listen(profile, audio)


@pytest.mark.parametrize("arguments", [None, '{"noise_topic_ids":["secret-output"]}'])
async def test_schema_failure_logs_only_safe_metadata(
    arguments: str | None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    profile = listen_profile("http://test/v1")
    message: dict[str, Any] = {"role": "assistant", "content": "secret-output"}
    if arguments is not None:
        message["tool_calls"] = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "SummaryDecision", "arguments": arguments},
            }
        ]

    def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            },
        )

    client = LangChainAi()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        model = ChatOpenAI(
            model=profile.model,
            api_key=SecretStr("test-key"),
            base_url=profile.base_url,
            http_async_client=http_client,
        )
        monkeypatch.setattr(client, "_model", lambda _: model)
        with pytest.raises(InvalidModelOutput) as raised:
            await client.summarize(profile, ["动物出镜"])

    assert "llm_structured_output_failed" in caplog.text
    assert f"tool_calls={int(arguments is not None)}" in caplog.text
    assert "parsed_none=True" in caplog.text
    assert "finish_reason=stop" in caplog.text
    assert "error_type=" in caplog.text
    assert "secret-output" not in caplog.text + str(raised.value)
