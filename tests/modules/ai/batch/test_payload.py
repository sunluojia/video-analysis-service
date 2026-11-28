import json
from uuid import uuid4

import pytest

from video_analysis.integrations.llm.batch_payload import (
    LINE_LIMIT,
    OversizedBatchLine,
    build_line,
    parse_result,
)
from video_analysis.modules.ai.call.formatting import filter_frame_evidence
from video_analysis.modules.ai.call.models import AiProfile, Usage
from video_analysis.modules.analysis.job.results import (
    CreatorTags,
    Listening,
    PeopleInFrame,
    PersonView,
)
from video_analysis.modules.scheduling.execution.ports import Answer, Rejected, VideoMaterial
from video_analysis.modules.scheduling.task.models import TaskKind

URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def profile(**params) -> AiProfile:
    return AiProfile(uuid4(), "openai", "qwen3.8-flash", URL, None, params, 5, "prompt", None, None)


def test_request_uses_native_batch_fields_and_jpeg_data_url(tmp_path):
    jpg = tmp_path / "000.jpg"
    jpg.write_bytes(b"jpeg")
    material = VideoMaterial([jpg], Listening(sounds=[], transcript="brief"), "description", [])
    line = build_line(
        "frame-task",
        profile(
            temperature=0,
            extra_body={"enable_thinking": False, "thinking_budget": 50, "stream_options": {}},
            streaming=True,
            stream_usage=True,
            cache_control={"type": "ephemeral"},
        ),
        TaskKind.RECOGNIZE,
        material,
        80_000_000,
    )
    payload = json.loads(line.data)
    assert payload["custom_id"] == "frame-task"
    assert payload["url"] == "/v1/chat/completions" and payload["method"] == "POST"
    body = payload["body"]
    assert body["model"] == "qwen3.8-flash"
    assert body["enable_thinking"] is False and body["temperature"] == 0
    assert not set(body) & {
        "extra_body",
        "streaming",
        "stream_usage",
        "cache_control",
        "thinking_budget",
        "stream_options",
    }
    tool = body["tools"][0]["function"]
    assert body["tool_choice"]["function"]["name"] == tool["name"] == "Recognition"
    assert "people" in tool["parameters"]["required"]
    people = tool["parameters"]["properties"]["people"]
    assert people["type"] == "object"
    assert people["properties"]["views"]["items"]["enum"] == [item.value for item in PersonView]
    assert (
        body["messages"][1]["content"][1]["image_url"]["url"] == "data:image/jpeg;base64,anBlZw=="
    )
    assert line.frame_count == 1


def test_oversized_jpeg_is_fallback_before_encoding(tmp_path):
    jpg = tmp_path / "000.jpg"
    jpg.write_bytes(b"a" * (LINE_LIMIT * 3 // 4))
    material = VideoMaterial([jpg], Listening(sounds=[], transcript=""), "", [])
    with pytest.raises(OversizedBatchLine):
        build_line("frame-task", profile(), TaskKind.RECOGNIZE, material, 80_000_000)


@pytest.mark.parametrize("format", ["tool", "json"])
def test_result_parses_structure_and_usage(format):
    result = {"tags": ["makeup"]}
    text = json.dumps(result)
    msg = (
        {"content": text}
        if format == "json"
        else {"tool_calls": [{"function": {"name": "CreatorTags", "arguments": text}}]}
    )
    row = {
        "custom_id": "summary",
        "response": {
            "status_code": 200,
            "body": {
                "choices": [{"message": msg}],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 3},
                },
            },
        },
    }
    assert parse_result(TaskKind.SUMMARIZE, row) == Answer(CreatorTags(**result), Usage(12, 5, 3))


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"error": {"code": "DataInspectionFailed", "message": "hidden"}}, Rejected),
        ({"response": {"status_code": 400, "body": {"error": {"message": "hidden"}}}}, Rejected),
        (
            {"response": {"status_code": 429, "body": {"error": {"message": "hidden"}}}},
            RuntimeError,
        ),
        ({"response": {"status_code": 200, "body": {"choices": []}}}, RuntimeError),
        ({"response": []}, RuntimeError),
    ],
)
def test_failures_do_not_echo_provider_bodies(row, expected):
    result = parse_result(TaskKind.RECOGNIZE, row)
    assert isinstance(result, expected)
    assert "hidden" not in str(result)


def recognize(arguments, *, tool="Recognition"):
    row = {
        "response": {
            "status_code": 200,
            "body": {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [{"function": {"name": tool, "arguments": arguments}}]
                        }
                    }
                ]
            },
        }
    }
    return parse_result(TaskKind.RECOGNIZE, row)


@pytest.mark.parametrize(
    ("entry", "view"),
    [
        ("back_view", PersonView.BACK_VIEW),
        ({"person_id": 0, "view": "face"}, PersonView.FACE),
        ({"frame_index": 1, "type": "head"}, PersonView.HEAD),
        ({"person_id": 0, "view_type": "back_view"}, PersonView.BACK_VIEW),
        ({"visibility": "upper_body"}, PersonView.UPPER_BODY),
        ({"face_visibility": "upper_body"}, PersonView.UPPER_BODY),
        ({"face": True, "upper_body": True, "back_view": False}, PersonView.FACE),
        ({"face_visible": True, "upper_body_visible": True}, PersonView.FACE),
    ],
)
def test_recognize_decodes_observed_people_shapes(entry, view):
    people = json.dumps({"frame_index": 1, "views": [entry]})
    result = recognize(json.dumps({"people": people, "tags": ["有9人出镜"], "summary": "video"}))

    assert result.value.people == PeopleInFrame(frame_index=1, views=[view])
    tags = result.value.display_tags(Listening(sounds=[]))
    assert tags == (["人脸出镜", "1人出镜"] if view == PersonView.FACE else ["1人出镜"])


def test_recognize_counts_only_supported_people_in_the_selected_frame():
    result = recognize(
        {
            "tags": ["有6人出镜"],
            "summary": "video",
            "people": {
                "frame_index": 0,
                "views": [
                    {"person_id": 0, "frame_index": 0, "type": "head"},
                    {"person_id": 0, "view": "upper_body"},
                    {"person_id": 1, "frame_index": 2, "type": "face"},
                    {"person_id": 2, "view": "hand"},
                    "back_view",
                ],
                "count_uncertain": True,
            },
        }
    )

    assert result.value.people.views == [PersonView.HEAD, PersonView.BACK_VIEW]
    assert result.value.display_tags(Listening(sounds=[])) == ["多人出镜"]
    filter_frame_evidence(result.value, 0)
    assert result.value.display_tags(Listening(sounds=[])) == []


@pytest.mark.parametrize(
    "people",
    [
        None,
        '{"views":[{"person_id":0,"visibility":"face"}]}',
        '{"frame_index":0,"views":[]}',
        '{"frame_index":0,"views":["arm",{"view":"hand"},{"face":false},{"visibility":"partial"}]}',
    ],
)
def test_recognize_does_not_infer_people_counts_without_supported_same_frame_views(people):
    result = recognize(
        json.dumps({"people": people, "tags": ["仅肢体出镜", "有1人出镜"], "summary": "video"})
    )

    assert result.value.people.views == []
    assert result.value.display_tags(Listening(sounds=[])) == ["仅肢体出镜"]


@pytest.mark.parametrize(
    ("tags", "view", "expected"),
    [
        (["仅肢体出镜", "有1人出镜"], "upper_body", ["仅肢体出镜"]),
        (["肢体出镜"], "upper_body", ["仅肢体出镜"]),
        ([], "upper_body", ["1人出镜"]),
        (["仅肢体出镜"], "face", ["人脸出镜", "1人出镜"]),
        (["仅肢体出镜"], "head", ["1人出镜"]),
        (["仅肢体出镜"], "back_view", ["1人出镜"]),
    ],
)
def test_recognize_does_not_turn_contradictory_upper_body_evidence_into_a_count(
    tags, view, expected
):
    people = json.dumps({"frame_index": 0, "views": [{"frame_index": 0, "view": view}]})
    result = recognize(json.dumps({"tags": tags, "people": people, "summary": "video"}))
    filter_frame_evidence(result.value, 6)

    assert result.value.display_tags(Listening(sounds=[])) == expected
    assert bool(result.value.people.views) == (expected != ["仅肢体出镜"])


def test_recognize_salvages_a_single_product_and_omits_the_size_without_a_value():
    result = recognize(
        {
            "tags": [],
            "summary": "video",
            "products": {
                "name": "卫衣",
                "evidence": "可见吊牌",
                "sizes": [
                    {"evidence": "标签边缘", "frame_indices": [0]},
                    {"value": "XL", "evidence": "吊牌", "frame_indices": [1]},
                ],
            },
        }
    )

    [product] = result.value.products
    assert product.name == "卫衣"
    assert [size.value for size in product.sizes] == ["XL"]


@pytest.mark.parametrize(
    ("appearances", "indices"),
    [
        ('\n[{"evidence":"incomplete", broken}]\n', []),
        (
            [
                {"evidence": "no frame"},
                {"frame_index": 0, "skin_tone": "白肤色", "evidence": "frame"},
            ],
            [0],
        ),
        ('[{"frame_index":0,"skin_tone":"白肤色","evidence":"frame"}', [0]),
    ],
)
def test_recognize_retains_only_valid_optional_appearances(appearances, indices):
    result = recognize({"tags": [], "summary": "video", "appearances": appearances})

    assert [observation.frame_index for observation in result.value.appearances] == indices


@pytest.mark.parametrize("encode", [lambda tags: tags, json.dumps])
def test_recognize_unwraps_a_single_nested_list_of_tags(encode):
    result = recognize({"tags": encode([["产品展示", "开箱"]]), "summary": "video"})

    assert result.value.tags == ["产品展示", "开箱"]


def test_recognize_keeps_complete_topic_translations_when_one_has_no_translation():
    result = recognize(
        {
            "tags": [],
            "summary": "video",
            "topic_translations": [
                {"topic": "#makeup", "translation": "美妆"},
                {"topic": "#untranslated"},
            ],
        }
    )

    assert result.value.published_topic_tags() == ["#美妆"]


@pytest.mark.parametrize(
    ("arguments", "tags", "summary"),
    [
        ({"summary": "video"}, [], "video"),
        ({"tags": '["产品展示"]\n概要没有单列'}, ["产品展示"], ""),
    ],
)
def test_recognize_retains_reported_fields_without_inventing_missing_text(arguments, tags, summary):
    result = recognize(arguments)

    assert result.value.tags == tags
    assert result.value.summary == summary


@pytest.mark.parametrize(
    ("arguments", "tool", "reason"),
    [
        ('{"tags": {"sensitive-fixture": 1},"summary":"video"}', "Recognition", "tags/list_type"),
        ("{sensitive-fixture", "Recognition", "arguments are not valid JSON"),
        ('{"sensitive-fixture": 1}', "other-sensitive-fixture", "invalid completion envelope"),
        ({}, "Recognition", "tags/missing"),
    ],
)
def test_recognize_logs_only_safe_structured_failure_reasons(arguments, tool, reason, caplog):
    result = recognize(arguments, tool=tool)

    assert str(result) == "Bailian Batch returned an invalid structured result"
    assert reason in caplog.text
    assert "sensitive-fixture" not in caplog.text
