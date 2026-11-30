import pytest
from pydantic import ValidationError

from video_analysis.modules.ai.call.formatting import filter_frame_evidence, summary_prompt
from video_analysis.modules.ai.prompt.builtin import BUILTIN_PROMPTS
from video_analysis.modules.analysis.job.results import (
    AgeGroup,
    Listening,
    PeopleInFrame,
    Recognition,
    SkinTone,
    Sound,
    TopicTranslation,
    merge_listening,
)
from video_analysis.modules.analysis.job.summary_selector import (
    SummaryDecision,
    apply_summary_decision,
)
from video_analysis.modules.analysis.job.tag_rules import PersonFrameView, build_summary_candidates
from video_analysis.modules.scheduling.task.models import TaskKind


def test_tag_content_and_count_are_controlled_by_the_prompt() -> None:
    tags = ["#护肤", "护肤", "Makeup", "makeup", "美妆", "美妆"] + [
        f"标签{number}" for number in range(21)
    ]

    assert Recognition(tags=tags, summary="").tags == tags


def test_products_keep_sizes_and_their_sources() -> None:
    output = {
        "tags": ["卫衣大号"],
        "summary": "",
        "products": [
            {
                "name": "卫衣",
                "brand": "Acme",
                "original_name": "Acme Hoodie",
                "frame_indices": [1],
                "evidence": "吊牌上的品牌",
                "sizes": [{"value": "L", "transcript_quote": "我穿 L 码", "evidence": "口述尺码"}],
            }
        ],
    }

    [product] = Recognition.model_validate(output).model_dump(mode="json")["products"]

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
    recognition = Recognition(
        tags=raw_tags,
        summary="",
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
    recognition = Recognition.model_validate(
        {
            "tags": ["产品展示", "XL"],
            "summary": "",
            "products": [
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
        }
    )

    assert recognition.display_tags(Listening(sounds=[])) == [
        "产品展示",
        "卫衣",
        "卫衣XL码",
        "手套",
        "手套中号",
    ]
    assert [product.sizes[0].value for product in recognition.products] == ["XL", "medium"]


def test_display_projects_appearance_categories_with_independent_evidence() -> None:
    recognition = Recognition.model_validate(
        {
            "tags": ["人脸出镜"],
            "summary": "",
            "appearances": [
                {"frame_index": 1, "age_group": "25-34岁", "evidence": "清楚的正脸"},
                {"frame_index": 2, "skin_tone": "偏白肤色", "evidence": "可见手臂的色调"},
            ],
        }
    )

    assert recognition.display_tags(Listening(sounds=[])) == ["25-34岁", "偏白肤色"]


@pytest.mark.parametrize("closing_bracket", ["]", ""])
def test_recognition_decodes_lists_returned_as_strings(closing_bracket: str) -> None:
    recognition = Recognition.model_validate(
        {
            "tags": ["日常"],
            "summary": "",
            "appearances": '[{"frame_index": 0, "skin_tone": "白肤色", "evidence": "手臂可见"}]',
            "topic_translations": '[{"topic": "#coffee", "translation": "咖啡"}' + closing_bracket,
        }
    )

    assert recognition.appearance_tags() == ["白肤色"]
    assert recognition.published_topic_tags() == ["#咖啡"]


def face(age_group: str, skin_tone: str) -> Recognition:
    return Recognition.model_validate(
        {
            "tags": [],
            "people": {"frame_index": 0, "views": ["face"]},
            "summary": "",
            "appearances": [
                {
                    "frame_index": 0,
                    "age_group": age_group,
                    "skin_tone": skin_tone,
                    "evidence": "近景人脸",
                }
            ],
        }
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
    assert face(age_group, skin_tone).display_tags(Listening(sounds=[])) == tags


def test_creator_keeps_only_appearance_values_seen_in_its_videos() -> None:
    video = face("18-24岁", "偏黄肤色")
    candidates = build_summary_candidates([video.display_tags(Listening(sounds=[]))])
    assert apply_summary_decision(candidates, SummaryDecision()) == [
        "人脸出镜",
        "1人出镜",
        "18-24岁",
        "偏黄肤色",
    ]


def test_listed_values_in_old_tags_count_as_appearance() -> None:
    listed = [*AgeGroup, *SkinTone]

    assert Recognition(tags=["美妆", *listed], summary="").appearance_tags() == listed


@pytest.mark.parametrize("prefix", ["", " ", "\t\u3000"])
def test_duration_is_not_a_tag(prefix: str) -> None:
    recognition = Recognition(tags=["生活记录", f"{prefix}视频时长8秒", "#美食"], summary="")

    assert recognition.display_tags(Listening(sounds=[])) == ["生活记录", "#美食"]


@pytest.mark.parametrize(
    "invalid_tag",
    [
        "无明显美甲",
        "没有美甲",
        "没有滤镜",
        "无人脸出镜",
        "无明显妆容",
        "无妆容",
        "无宠物",
        "无小孩",
        "采样未见宠物",
        "采样未见小孩",
        "未见健身",
        "不确定是儿童",
        "无法判断肤色",
        " 未知妆容 ",
        "疑似宠物",
        "#没有美甲",
    ],
)
def test_negative_and_uncertain_tags_are_removed_even_without_a_conflict(invalid_tag: str) -> None:
    video = Recognition(tags=[invalid_tag, "无人出镜"], summary="")
    assert video.display_tags(Listening(sounds=[Sound.AMBIENT])) == ["无人出镜", "无口播"]


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (["肢体出镜", "1人出镜", "多人出镜"], ["仅肢体出镜"]),
        (["无人出镜", "有1人出镜"], ["无人出镜"]),
        (["有1人出镜", "人脸出镜"], []),
        (["人脸出镜", "仅肢体出镜", "2人出镜"], ["仅肢体出镜"]),
    ],
)
def test_video_without_people_evidence_drops_counts_and_face(
    tags: list[str], expected: list[str]
) -> None:
    assert Recognition(tags=tags, summary="").display_tags(Listening(sounds=[])) == expected


def test_summary_keeps_both_face_and_body_and_drops_negative_sides_of_conflicts() -> None:
    videos = [
        Recognition(tags=["肢体出镜", "无明显美甲", "无宠物"], summary=""),
        Recognition(
            tags=["有美甲", "动物出镜"],
            people=PeopleInFrame(frame_index=0, views=[PersonFrameView.FACE]),
            summary="",
        ),
    ]
    candidates = build_summary_candidates(
        [video.display_tags(Listening(sounds=[])) for video in videos]
    )
    assert apply_summary_decision(candidates, SummaryDecision()) == [
        "仅肢体出镜",
        "有美甲",
        "动物出镜",
        "人脸出镜",
        "1人出镜",
    ]


@pytest.mark.parametrize("label", ["小孩", "婴幼儿", "幼儿", "儿童", "青少年"])
def test_child_detection_adds_age_and_omits_separate_counts(label: str) -> None:
    video = Recognition(
        tags=[label, "1个小孩", "2个小孩"],
        people=PeopleInFrame(frame_index=0, views=[PersonFrameView.CHILD_BODY]),
        summary="背对镜头的小孩。",
    )

    assert video.display_tags(Listening(sounds=[])) == [label, "1人出镜", "24岁及以下"]


def test_recognition_prompt_and_schema_use_the_same_people_evidence() -> None:
    prompt = BUILTIN_PROMPTS[TaskKind.RECOGNIZE]
    assert "成人背影和无清晰人脸的躯干不计数" in prompt
    assert "小孩身形或背影用 child_body" in prompt
    assert "无法辨认人物的局部躯干时不计数" in prompt
    assert '"views": []' in prompt
    schema = Recognition.model_json_schema()["$defs"]
    assert schema["PersonFrameView"]["enum"] == ["face", "child_body"]
    description = schema["PeopleInFrame"]["properties"]["views"]["description"]
    assert "成人只凭清晰人脸计数" in description
    assert "child_body 表示未露脸但清晰可辨的真人小孩" in description


@pytest.mark.parametrize("view", ["head", "upper_body", "back_view"])
def test_people_schema_rejects_unsupported_views(view: str) -> None:
    with pytest.raises(ValidationError, match=r"face.*child_body"):
        PeopleInFrame.model_validate({"frame_index": 0, "views": [view]})


def test_summary_prompt_describes_a_delete_only_candidate_decision() -> None:
    prompt = BUILTIN_PROMPTS[TaskKind.SUMMARIZE]
    assert "从 0 开始编号的候选标签列表" in prompt
    assert "只做减法，只引用输入编号" in prompt
    assert "严禁新增、改写" in prompt
    assert "{drop_id, keep_id}" in prompt
    assert '"redundant_drops": [], "noise_topic_ids": []' in prompt
    assert "noise_topic_ids 仅填带 # 或 ＃ 的噪声候选编号" in prompt
    assert "5～15" not in prompt
    assert "场景只保留具体类别" not in prompt
    assert all(
        topic in prompt
        for topic in ("#二手购物分享", "#回忆录书籍", "#开心果", "#快乐小狗", "#ASMR")
    )


def test_limb_only_record_with_visible_skin_does_not_generate_a_people_count() -> None:
    video = Recognition.model_validate(
        {
            "tags": ["仅肢体出镜", "有1人出镜", "多人出镜", "人脸出镜", "产品展示"],
            "people": {"views": []},
            "appearances": [{"frame_index": 0, "skin_tone": "白肤色", "evidence": "手背"}],
            "summary": "只看到手指和手臂。",
        }
    )
    filter_frame_evidence(video, 1)

    assert video.display_tags(Listening(sounds=[])) == ["仅肢体出镜", "产品展示", "白肤色"]
    assert summary_prompt(video.display_tags(Listening(sounds=[]))) == (
        "0: 仅肢体出镜\n1: 产品展示\n2: 白肤色"
    )


@pytest.mark.parametrize(
    ("views", "uncertain", "summary", "expected"),
    [
        ([], False, "能辨认出成年人的背影。", []),
        ([PersonFrameView.CHILD_BODY], False, "能辨认出小孩的背影。", ["1人出镜"]),
        (
            [PersonFrameView.FACE, PersonFrameView.CHILD_BODY],
            False,
            "能看见成人人脸和小孩背影。",
            ["人脸出镜", "2人出镜"],
        ),
        ([PersonFrameView.CHILD_BODY] * 2, True, "至少有两名小孩背对镜头。", ["多人出镜"]),
        ([PersonFrameView.CHILD_BODY], True, "只辨认出一名小孩。", ["1人出镜"]),
    ],
)
def test_people_count_is_derived_from_one_valid_frame(
    views: list[PersonFrameView], uncertain: bool, summary: str, expected: list[str]
) -> None:
    video = Recognition(
        tags=["人脸出镜", "有9人出镜", "多人出镜"],
        people=PeopleInFrame(frame_index=1, views=views, count_uncertain=uncertain),
        summary=summary,
    )
    filter_frame_evidence(video, 2)

    assert video.display_tags(Listening(sounds=[])) == expected


@pytest.mark.parametrize("frame_index", [None, -1, 2])
def test_people_with_missing_or_invalid_frame_index_cannot_support_a_count(
    frame_index: int | None,
) -> None:
    video = Recognition(
        tags=["1人出镜"],
        people=PeopleInFrame(frame_index=frame_index, views=[PersonFrameView.FACE]),
        summary="",
    )
    filter_frame_evidence(video, 2)

    assert video.people == PeopleInFrame(views=[])
    assert video.display_tags(Listening(sounds=[])) == []


def test_creator_counts_must_come_from_individual_videos() -> None:
    videos = [
        Recognition(
            tags=[],
            people=PeopleInFrame(frame_index=0, views=[PersonFrameView.CHILD_BODY]),
            summary="",
        ),
        Recognition(
            tags=[],
            people=PeopleInFrame(frame_index=0, views=[PersonFrameView.FACE] * 2),
            summary="",
        ),
        Recognition(tags=["仅肢体出镜", "4人出镜"], summary=""),
    ]
    candidates = build_summary_candidates(
        [video.display_tags(Listening(sounds=[])) for video in videos]
    )
    assert candidates == ["1人出镜", "人脸出镜", "2人出镜", "仅肢体出镜"]


def test_creator_can_group_distinct_supported_multi_person_counts_without_adding_them() -> None:
    videos = [
        Recognition(
            tags=[],
            people=PeopleInFrame(frame_index=0, views=[PersonFrameView.FACE] * count),
            summary="",
        )
        for count in (2, 4)
    ]
    video_tags = [video.display_tags(Listening(sounds=[])) for video in videos]
    assert build_summary_candidates(video_tags) == ["人脸出镜", "多人出镜"]
    assert build_summary_candidates(video_tags[:1]) == ["人脸出镜", "2人出镜"]


def test_gender_aliases_merge_without_changing_skin_tone_or_related_content() -> None:
    video = Recognition(
        tags=["女性呈现", "男性呈现", "中性呈现", "女性", "中性肤色", "中性穿搭"], summary=""
    )
    expected = ["女性", "男性", "中性", "中性穿搭", "中性肤色"]

    assert video.display_tags(Listening(sounds=[])) == expected


def test_display_filters_generic_scenes_english_and_emoji_and_keeps_supported_labels() -> None:
    video = Recognition(
        tags=[
            "其它户外",
            "其它室内",
            "其他户外",
            "其他室内",
            "Makeup",
            "#美妆ASMR",
            "＃TikTok商店",
            "开心🙂",
            "#美妆💄",
            "室内",
            "自然户外",
            "动物出镜",
            "狗",
            "贵宾犬",
            "养狗",
            "滤镜",
            "vlog",
            "卫衣XL码",
            "#ASMR",
        ],
        topic_translations=[
            TopicTranslation(topic="#asmr", translation="ASMR"),
            TopicTranslation(topic="#pistachio", translation="开心果"),
            TopicTranslation(topic="#filter", translation="Filter滤镜"),
            TopicTranslation(topic="#hair", translation="美发🎀"),
        ],
        summary="",
    )

    assert video.display_tags(Listening(sounds=[])) == [
        "室内",
        "自然户外",
        "动物出镜",
        "狗",
        "贵宾犬",
        "养狗",
        "滤镜",
        "vlog",
        "卫衣XL码",
        "#ASMR",
        "#开心果",
    ]


@pytest.mark.parametrize("identity", ["拉丁裔", "#拉丁裔", "＃拉丁裔", "#宝妈"])
def test_summary_preserves_identity_spelling_from_the_video(identity: str) -> None:
    video = Recognition(tags=["生活记录", identity, identity], summary="")
    candidates = build_summary_candidates([video.display_tags(Listening(sounds=[]))])
    assert apply_summary_decision(candidates, SummaryDecision()) == ["生活记录", identity]
