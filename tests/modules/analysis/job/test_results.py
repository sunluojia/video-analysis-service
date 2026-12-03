from typing import Any

import pytest
from pydantic import ValidationError

from video_analysis.modules.ai.prompt.builtin import BUILTIN_PROMPTS
from video_analysis.modules.analysis.job.results import (
    AgeGroup,
    Listening,
    PeopleInFrame,
    PersonView,
    Recognition,
    SkinTone,
    Sound,
    TopicTranslation,
    merge_listening,
    summary_candidates,
)
from video_analysis.modules.scheduling.task.models import TaskKind

SILENT = Listening(sounds=[])


def video(**fields: Any) -> Recognition:
    return Recognition.model_validate({"tags": [], "people": {}, "summary": "", **fields})


def test_tag_content_and_count_are_controlled_by_the_prompt() -> None:
    tags = ["#护肤", "护肤", "Makeup", "makeup", "美妆", "美妆"] + [
        f"标签{number}" for number in range(21)
    ]

    assert video(tags=tags).tags == tags


def test_products_keep_sizes_and_their_sources() -> None:
    recognition = video(
        tags=["卫衣大号"],
        products=[
            {
                "name": "卫衣",
                "brand": "Acme",
                "original_name": "Acme Hoodie",
                "frame_indices": [1],
                "evidence": "吊牌上的品牌",
                "sizes": [{"value": "L", "transcript_quote": "我穿 L 码", "evidence": "口述尺码"}],
            }
        ],
    )

    [product] = recognition.model_dump(mode="json")["products"]

    assert product["frame_indices"] == [1]
    assert product["evidence"] == "吊牌上的品牌"
    assert product["sizes"] == [
        {"frame_indices": [], "transcript_quote": "我穿 L 码", "evidence": "口述尺码", "value": "L"}
    ]


def test_listening_is_merged_in_time_order_and_drops_silence_when_other_sounds_exist() -> None:
    merged = merge_listening(
        [
            Listening(sounds=[Sound.SILENCE]),
            Listening(sounds=[Sound.SPEECH, Sound.MUSIC], transcript="第一句"),
            Listening(sounds=[Sound.SPEECH], transcript="第二句"),
        ]
    )
    assert merged.sounds == [Sound.SPEECH, Sound.MUSIC]
    assert merged.transcript == "第一句\n第二句"
    assert merge_listening([]).sounds == []


@pytest.mark.parametrize(
    ("sounds", "sound_tags"),
    [
        ([Sound.MUSIC, Sound.SPEECH], ["口播"]),
        ([Sound.AMBIENT, Sound.MUSIC], ["纯音乐"]),
        ([Sound.AMBIENT], ["无口播"]),
        ([Sound.SILENCE], ["无口播"]),
        ([], []),
    ],
)
def test_display_tags_use_listening_and_keep_publisher_topics_after_content(
    sounds: list[Sound], sound_tags: list[str]
) -> None:
    raw_tags = ["#游戏", "纯音乐", "服装", "服装"]
    recognition = video(
        tags=raw_tags,
        topic_translations=[
            TopicTranslation(topic="#game", translation="游戏"),
            TopicTranslation(topic="#outfit", translation="服装"),
            TopicTranslation(topic="#unknown", translation=""),
        ],
    )

    assert recognition.display_tags(Listening(sounds=sounds)) == [
        "服装",
        *sound_tags,
        "#游戏",
        "#服装",
    ]
    assert recognition.tags == raw_tags


def test_display_tags_join_recorded_sizes_to_their_own_products() -> None:
    recognition = video(
        tags=["产品展示", "XL"],
        products=[
            {
                "name": "卫衣",
                "evidence": "卫衣吊牌",
                "sizes": [{"value": "XL", "evidence": "同一件卫衣的吊牌"}],
            },
            {
                "name": "手套",
                "evidence": "口述",
                "sizes": [{"value": "medium", "evidence": "手套包装"}],
            },
        ],
    )

    assert recognition.display_tags(SILENT) == ["产品展示", "卫衣", "卫衣XL码", "手套", "手套中号"]
    assert [product.sizes[0].value for product in recognition.products] == ["XL", "medium"]


def test_content_tags_are_kept_even_when_they_start_like_a_negation() -> None:
    recognition = video(
        tags=["无人机航拍", "无袖连衣裙", "可能性探索"],
        products=[{"name": "无线耳机", "evidence": "画面中的耳机盒"}],
    )

    assert recognition.display_tags(SILENT) == [
        "无人机航拍",
        "无袖连衣裙",
        "可能性探索",
        "无线耳机",
    ]


@pytest.mark.parametrize("prefix", ["", " ", "\t　"])
def test_duration_is_not_a_tag(prefix: str) -> None:
    recognition = video(tags=["生活记录", f"{prefix}视频时长8秒", "#美食"])

    assert recognition.display_tags(SILENT) == ["生活记录", "#美食"]


@pytest.mark.parametrize("closing_bracket", ["]", ""])
def test_recognition_decodes_lists_and_objects_returned_as_strings(closing_bracket: str) -> None:
    recognition = Recognition.model_validate(
        {
            "tags": '["日常"]',
            "people": '{"frame_index": 0, "views": ["face"]}',
            "summary": "",
            "appearances": '[{"frame_index": 0, "skin_tone": "白肤色", "evidence": "手臂可见"}]',
            "topic_translations": '[{"topic": "#coffee", "translation": "咖啡"}' + closing_bracket,
        }
    )

    assert recognition.display_tags(SILENT) == ["日常", "人脸出镜", "1人出镜", "白肤色", "#咖啡"]


def face(age_group: str, skin_tone: str) -> Recognition:
    return video(
        people={"frame_index": 0, "views": ["face"]},
        appearances=[
            {
                "frame_index": 0,
                "age_group": age_group,
                "skin_tone": skin_tone,
                "evidence": "近景人脸",
            }
        ],
    )


@pytest.mark.parametrize(
    ("age_group", "skin_tone", "tags"),
    [
        ("18-24岁", "偏黄肤色", ["人脸出镜", "1人出镜", "18-24岁", "偏黄肤色"]),
        ("成年人", "无法判断肤色", ["人脸出镜", "1人出镜"]),
    ],
)
def test_appearance_keeps_values_outside_the_list_of_the_same_kind(
    age_group: str, skin_tone: str, tags: list[str]
) -> None:
    assert face(age_group, skin_tone).display_tags(SILENT) == tags


def test_listed_values_in_old_tags_count_as_appearance() -> None:
    listed = [*AgeGroup, *SkinTone]

    assert video(tags=["美妆", *listed]).appearance_tags() == listed


def test_evidence_must_point_to_a_frame_that_was_sent() -> None:
    recognition = video(
        people={"frame_index": 3, "views": ["face"]},
        appearances=[
            {"frame_index": 0, "age_group": "25-34岁", "evidence": "清楚的正脸"},
            {"frame_index": 3, "skin_tone": "白肤色", "evidence": "第四张"},
            {"frame_index": 1, "skin_tone": "白肤色", "evidence": " "},
        ],
    )

    recognition.drop_unseen_evidence(3)

    assert recognition.people == PeopleInFrame()
    assert recognition.display_tags(SILENT) == ["25-34岁"]


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (["仅肢体出镜", "1人出镜", "多人出镜"], ["仅肢体出镜"]),
        (["无人出镜", "有1人出镜"], ["无人出镜"]),
        (["人脸出镜", "仅肢体出镜", "2人出镜"], ["仅肢体出镜"]),
    ],
)
def test_counts_and_faces_written_by_the_model_need_people_evidence(
    tags: list[str], expected: list[str]
) -> None:
    assert video(tags=tags).display_tags(SILENT) == expected


def test_counted_people_replace_the_models_own_presence_tags() -> None:
    recognition = video(
        tags=["仅肢体出镜", "无人出镜", "有9人出镜", "产品展示"],
        people={"frame_index": 1, "views": ["face", "child_body"]},
    )

    assert recognition.display_tags(SILENT) == ["产品展示", "人脸出镜", "2人出镜"]


def test_creator_counts_come_from_individual_videos() -> None:
    videos = [
        video(people={"frame_index": 0, "views": ["child_body"]}),
        video(people={"frame_index": 0, "views": ["face", "face"]}),
        video(people={"frame_index": 0, "views": ["face"] * 4}),
        video(tags=["仅肢体出镜"]),
    ]

    candidates = summary_candidates([item.display_tags(SILENT) for item in videos])

    assert candidates == ["1人出镜", "人脸出镜", "多人出镜", "仅肢体出镜"]


def test_recognition_prompt_and_schema_use_the_same_people_evidence() -> None:
    prompt = BUILTIN_PROMPTS[TaskKind.RECOGNIZE]
    assert "成人背影和无清晰人脸的躯干不计数" in prompt
    assert "小孩身形或背影用 child_body" in prompt
    assert '"views": []' in prompt
    assert "不从外观、声音或服装推断人物的性别身份" not in prompt
    assert "至少两类独立线索" not in prompt
    assert "性别标签" in prompt
    assert "一套人物基础属性" in prompt
    schema = Recognition.model_json_schema()
    assert "people" in schema["required"]
    assert schema["$defs"]["PersonView"]["enum"] == [view.value for view in PersonView]


@pytest.mark.parametrize("view", ["head", "upper_body", "back_view"])
def test_people_schema_rejects_unsupported_views(view: str) -> None:
    with pytest.raises(ValidationError, match=r"face.*child_body"):
        PeopleInFrame.model_validate({"frame_index": 0, "views": [view]})


def test_display_tags_keep_pure_english_tags_with_or_without_hash() -> None:
    recognition = video(
        tags=["#mellow", "mellow", "vlog", "ASMR", "Good morning!", "生活记录", "连体运动服S码"],
        topic_translations=[
            TopicTranslation(topic="#mellow", translation="mellow"),
            TopicTranslation(topic="#mellowsleep", translation="Mellow Sleep"),
            TopicTranslation(topic="#asmr", translation="ASMR"),
            TopicTranslation(topic="#sleep", translation="Mellow睡眠"),
            TopicTranslation(topic="#home", translation="家居"),
        ],
    )

    assert recognition.published_topic_tags() == [
        "#mellow",
        "#Mellow Sleep",
        "#ASMR",
        "#Mellow睡眠",
        "#家居",
    ]
    assert recognition.display_tags(SILENT) == [
        "mellow",
        "vlog",
        "ASMR",
        "Good morning!",
        "生活记录",
        "连体运动服S码",
        "#mellow",
        "#Mellow Sleep",
        "#ASMR",
        "#Mellow睡眠",
        "#家居",
    ]


def test_summary_prompt_describes_a_delete_only_candidate_decision() -> None:
    prompt = BUILTIN_PROMPTS[TaskKind.SUMMARIZE]
    assert "从 0 开始编号的候选标签列表" in prompt
    assert "只做减法，只引用输入编号" in prompt
    assert '"redundant_drops": [], "noise_topic_ids": []' in prompt
    assert "严禁把具体商品归并到大类" in prompt
    assert "只有表达同一个具体商品的前后修饰变体才归并" in prompt
    assert "爽肤水" in prompt and "身体乳" in prompt
