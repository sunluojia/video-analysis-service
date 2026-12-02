import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest
from openai import AsyncOpenAI

from video_analysis.integrations.llm import bailian_batch
from video_analysis.integrations.llm.bailian_batch import BailianBatch
from video_analysis.modules.ai.call.models import BAILIAN_BATCH, AiProfile, Usage
from video_analysis.modules.analysis.job.results import Listening, Recognition, SummaryDecision
from video_analysis.modules.scheduling.execution.ports import (
    Answer,
    InvalidModelOutput,
    Rejected,
    VideoMaterial,
)
from video_analysis.modules.scheduling.task.models import TaskKind

PROFILE = AiProfile(
    model_id=uuid4(),
    provider="openai",
    model="qwen3.8-flash",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    credential_ref=None,
    params={
        BAILIAN_BATCH: True,
        "streaming": True,
        "temperature": 0.2,
        "extra_body": {"enable_thinking": False},
    },
    timeout_seconds=30,
    prompt="识别规则",
    prompt_id=None,
    prompt_version=None,
)


def row(line: bytes) -> dict[str, Any]:
    assert line.endswith(b"\n")
    return json.loads(line)


async def test_recognition_request_matches_the_realtime_call(tmp_path: Path) -> None:
    frame = tmp_path / "000.jpg"
    frame.write_bytes(b"jpeg")
    material = VideoMaterial([frame], Listening(sounds=[]), "发布描述", ["#话题"])

    line = await BailianBatch().request("task-1", PROFILE, TaskKind.RECOGNIZE, material)

    request = row(line or b"")
    assert (request["custom_id"], request["method"], request["url"]) == (
        "task-1",
        "POST",
        "/v1/chat/completions",
    )
    body = request["body"]
    assert (body["model"], body["temperature"], body["enable_thinking"]) == (
        "qwen3.8-flash",
        0.2,
        False,
    )
    assert not {BAILIAN_BATCH, "streaming", "extra_body"} & body.keys()
    system, user = body["messages"]
    assert system == {"role": "system", "content": "识别规则"}
    text, image = user["content"]
    assert "发布描述" in text["text"]
    assert image == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,anBlZw=="}}
    [tool] = body["tools"]
    assert tool["function"]["name"] == "Recognition"
    assert body["tool_choice"] == {"type": "function", "function": {"name": "Recognition"}}


async def test_summary_request_numbers_the_candidates() -> None:
    line = await BailianBatch().request("task-2", PROFILE, TaskKind.SUMMARIZE, ["美妆", "#穿搭"])

    body = row(line or b"")["body"]
    assert body["messages"][1] == {
        "role": "user",
        "content": "0: 美妆\n1: #穿搭\n\nnoise_topic_ids 可用编号（仅限这些）：[1]",
    }
    assert body["tools"][0]["function"]["name"] == "SummaryDecision"


async def test_request_over_the_size_limit_is_left_to_realtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bailian_batch, "LINE_LIMIT", 100)

    assert await BailianBatch().request("task-3", PROFILE, TaskKind.SUMMARIZE, ["美妆"]) is None


def succeeded(arguments: str, usage: dict[str, Any] | None = None) -> dict[str, Any]:
    tool_call = {"function": {"name": "SummaryDecision", "arguments": arguments}}
    body = {"choices": [{"message": {"tool_calls": [tool_call]}}], "usage": usage}
    return {"custom_id": "task-1", "response": {"status_code": 200, "body": body}}


def failed(status: int | None, code: str = "InvalidParameter") -> dict[str, Any]:
    if status is None:
        return {"custom_id": "task-1", "error": {"code": "BatchExpired", "message": "过期"}}
    body = {"error": {"code": code, "message": "请求有误"}}
    return {"custom_id": "task-1", "response": {"status_code": status, "body": body}}


def test_answers_are_parsed_like_realtime_ones() -> None:
    usage = {"prompt_tokens": 30, "completion_tokens": 5, "prompt_tokens_details": None}
    answer = bailian_batch._answer(SummaryDecision, succeeded('{"noise_topic_ids":[1]}', usage))

    assert answer == Answer(SummaryDecision(noise_topic_ids=[1]), Usage(30, 5, None))


@pytest.mark.parametrize(
    ("result", "error"),
    [
        (failed(400), Rejected),
        (failed(429, "Throttling"), RuntimeError),
        (failed(500, "InternalError"), RuntimeError),
        (failed(None), RuntimeError),
        (succeeded("不是 JSON"), InvalidModelOutput),
        ({"custom_id": "task-1", "response": {"status_code": 200, "body": {}}}, InvalidModelOutput),
    ],
)
def test_failed_requests_say_whether_a_retry_can_help(
    result: dict[str, Any], error: type[Exception]
) -> None:
    answer = bailian_batch._answer(SummaryDecision, result)

    assert type(answer) is error


async def test_submits_a_file_and_collects_answers_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uploaded = []
    status = "in_progress"
    outputs = {
        "output-1": succeeded('{"tags":[],"people":{},"summary":"完成"}'),
        "error-1": failed(400) | {"custom_id": "task-2"},
    }

    def batch() -> dict[str, Any]:
        return {
            "id": "batch-1",
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "input_file_id": "file-1",
            "completion_window": "24h",
            "created_at": 0,
            "status": status,
            "output_file_id": "output-1",
            "error_file_id": "error-1",
            "request_counts": {"total": 2, "completed": 1, "failed": 1},
        }

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/compatible-mode/v1")
        if path == "/files":
            uploaded.append(request.content)
            file = {"id": "file-1", "object": "file", "bytes": 1, "created_at": 0}
            return httpx.Response(
                200, json=file | {"filename": "requests.jsonl", "purpose": "batch"}
            )
        if path in ("/batches", "/batches/batch-1"):
            return httpx.Response(200, json=batch())
        file_id = path.removeprefix("/files/").removesuffix("/content")
        return httpx.Response(200, text=json.dumps(outputs[file_id], ensure_ascii=False) + "\n")

    monkeypatch.setattr(
        bailian_batch,
        "_client",
        lambda profile: AsyncOpenAI(
            api_key="test-key",
            base_url=profile.base_url,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        ),
    )
    client = BailianBatch()

    assert await client.submit(PROFILE, b'{"custom_id":"task-1"}\n') == "batch-1"
    assert b'{"custom_id":"task-1"}' in uploaded[0]
    assert (await client.check(PROFILE, TaskKind.RECOGNIZE, "batch-1")).results is None

    status = "completed"
    progress = await client.check(PROFILE, TaskKind.RECOGNIZE, "batch-1")

    assert (progress.status, progress.completed, progress.failed) == ("completed", 1, 1)
    results = progress.results or {}
    answer = results["task-1"]
    assert isinstance(answer, Answer) and isinstance(answer.value, Recognition)
    assert answer.value.summary == "完成"
    assert isinstance(results["task-2"], Rejected)
