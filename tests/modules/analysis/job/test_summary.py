import pytest
from pydantic import ValidationError

from video_analysis.modules.analysis.job.results import (
    PeopleInFrame,
    PersonView,
    RedundantDrop,
    SummaryDecision,
    summary_candidates,
)


@pytest.mark.parametrize(
    ("views", "count_uncertain", "expected"),
    [
        ([], False, []),
        ([PersonView.FACE], False, ["人脸出镜", "1人出镜"]),
        ([PersonView.CHILD_BODY], True, ["1人出镜"]),
        ([PersonView.FACE, PersonView.CHILD_BODY], False, ["人脸出镜", "2人出镜"]),
        ([PersonView.FACE, PersonView.CHILD_BODY], True, ["人脸出镜", "多人出镜"]),
        ([PersonView.CHILD_BODY] * 2, True, ["多人出镜"]),
    ],
)
def test_people_tags_come_from_one_frame(
    views: list[PersonView], count_uncertain: bool, expected: list[str]
) -> None:
    people = PeopleInFrame(frame_index=0, views=views, count_uncertain=count_uncertain)

    assert people.tags() == expected


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (["1人出镜", "2人出镜"], ["1人出镜", "多人出镜"]),
        (["6人出镜"], ["多人出镜"]),
        (
            ["#横排", "日常", "两人出镜", "无人出镜", "三人出镜", "2+人出镜", "2人以上出镜"],
            ["日常", "多人出镜", "无人出镜", "#横排"],
        ),
        (["2人出镜", "3人出镜"], ["多人出镜"]),
        (["多人出镜", "2人出镜"], ["多人出镜"]),
        (["10人出镜", "日常", "多人出镜", "1人出镜"], ["多人出镜", "日常", "1人出镜"]),
    ],
)
def test_candidates_merge_different_multi_person_counts(
    tags: list[str], expected: list[str]
) -> None:
    assert summary_candidates([[tag] for tag in tags]) == expected


def test_candidates_are_deduplicated_in_order_with_topics_last() -> None:
    video_tags = [["   ", " #农场 ", "动物出镜"], ["  农场 ", "农场", "#农场", "无人机"]]

    assert summary_candidates(video_tags) == ["动物出镜", "农场", "无人机", "#农场"]


def test_decision_only_deletes_and_keeps_order() -> None:
    candidates = ["#随手发", "发型教程", "编发教学", "黑人女性", "＃临时话题", "室内", "#农场"]
    decision = SummaryDecision(
        redundant_drops=[RedundantDrop(drop_id=2, keep_id=1)], noise_topic_ids=[0, 4]
    )

    assert decision.apply(candidates) == ["发型教程", "黑人女性", "室内", "#农场"]


def test_topics_with_the_same_text_as_a_kept_label_are_dropped() -> None:
    candidates = [
        "#农场",
        "滤镜",
        "农场",
        "＃农场",
        "＃Mellow睡眠",
        "mellow睡眠",
        "#宠物",
        "＃宠物",
    ]

    assert SummaryDecision().apply(candidates) == ["滤镜", "农场", "#宠物"]
    deleted_label = SummaryDecision(redundant_drops=[RedundantDrop(drop_id=0, keep_id=1)])
    assert deleted_label.apply(["农场", "#农场"]) == ["#农场"]


def test_person_count_and_presence_tags_are_never_dropped_as_redundant() -> None:
    candidates = ["人脸出镜", "1人出镜", "生活记录", "日常片段", "仅肢体出镜", "多人出镜"]
    decision = SummaryDecision(
        redundant_drops=[
            RedundantDrop(drop_id=1, keep_id=0),  # 1人出镜 -> 人脸出镜（应忽略）
            RedundantDrop(drop_id=3, keep_id=2),  # 日常片段 -> 生活记录（正常去重）
            RedundantDrop(drop_id=4, keep_id=0),  # 仅肢体出镜 -> 人脸出镜（应忽略）
            RedundantDrop(drop_id=5, keep_id=0),  # 多人出镜 -> 人脸出镜（应忽略）
        ]
    )

    assert decision.apply(candidates) == [
        "人脸出镜",
        "1人出镜",
        "生活记录",
        "仅肢体出镜",
        "多人出镜",
    ]
    assert SummaryDecision(
        redundant_drops=[RedundantDrop(drop_id=0, keep_id=1)]  # 人脸出镜 -> 1人出镜（应忽略）
    ).apply(["人脸出镜", "1人出镜"]) == ["人脸出镜", "1人出镜"]


def test_protected_drops_are_ignored_before_checking_chains() -> None:
    decision = SummaryDecision(
        redundant_drops=[
            RedundantDrop(drop_id=1, keep_id=0),  # 1人出镜 -> 人脸出镜
            RedundantDrop(drop_id=2, keep_id=1),  # 单人 -> 1人出镜
            RedundantDrop(drop_id=3, keep_id=4),  # #睡眠 -> mellow
            RedundantDrop(drop_id=5, keep_id=3),  # #睡眠助手 -> #睡眠
        ]
    )

    assert decision.apply(["人脸出镜", "1人出镜", "单人", "#睡眠", "mellow", "#睡眠助手"]) == [
        "人脸出镜",
        "1人出镜",
        "#睡眠",
    ]


def test_untranslated_latin_tags_are_dropped_and_topics_are_always_last() -> None:
    video_tags = [
        ["#宠物", "#mellow", "vlog", "ASMR", "人脸出镜", "1人出镜"],
        [
            "#Mellow Sleep",
            "mellow",
            "卫衣XL码",
            "#Mellow睡眠",
            "#𠮷ABC",
            "Old Spice Fiji套装",
            "#PacSun品牌",
            "#Sweetcrispy毛巾加热器",
            "#medicube防晒霜",
            "#Truly美妆",
            "#TikTok商店",
            "#Hers护发",
            "T恤",
            "SD卡",
            "LED绘画板",
            "上衣XS码",
            "B12维生素",
            "维生素D3",
            "口播",
            "＃ＯＯＴＤ",
            "＃家居",
        ],
    ]

    assert summary_candidates(video_tags) == [
        "人脸出镜",
        "1人出镜",
        "卫衣XL码",
        "T恤",
        "SD卡",
        "LED绘画板",
        "上衣XS码",
        "B12维生素",
        "维生素D3",
        "口播",
        "#宠物",
        "＃家居",
    ]
    assert SummaryDecision().apply([*video_tags[0], *video_tags[1]]) == [
        "人脸出镜",
        "1人出镜",
        "卫衣XL码",
        "T恤",
        "SD卡",
        "LED绘画板",
        "上衣XS码",
        "B12维生素",
        "维生素D3",
        "口播",
        "#宠物",
        "＃家居",
    ]


@pytest.mark.parametrize(
    ("decision", "error"),
    [
        (SummaryDecision(redundant_drops=[RedundantDrop(drop_id=2, keep_id=1)]), "超出候选范围"),
        (SummaryDecision(noise_topic_ids=[-1]), "超出候选范围"),
        (SummaryDecision(redundant_drops=[RedundantDrop(drop_id=0, keep_id=0)]), "删掉了用来保留"),
        (
            SummaryDecision(
                redundant_drops=[RedundantDrop(drop_id=0, keep_id=1)], noise_topic_ids=[1]
            ),
            "删掉了用来保留",
        ),
        (SummaryDecision(noise_topic_ids=[0]), "普通标签当作噪声话题"),
    ],
)
def test_decision_that_breaks_the_contract_is_rejected(
    decision: SummaryDecision, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        decision.apply(["农场", "#农场"])


def test_people_views_coerce_unambiguous_tool_output_without_losing_multiplicity() -> None:
    people = PeopleInFrame.model_validate(
        {
            "frame_index": 0,
            "views": [
                {"face": True},
                {"child_body": 1},
                "face",
                {"view": "child_body"},
                {"view": "face"},
                {"face": 1},
                {"child_body": True},
            ],
        }
    )
    assert people.views == [
        "face",
        "child_body",
        "face",
        "child_body",
        "face",
        "face",
        "child_body",
    ]
    assert people.tags() == ["人脸出镜", "7人出镜"]


@pytest.mark.parametrize(
    "item",
    [
        {"face": False},
        {"face": 0},
        {"face": 1.0},
        {"face": "1"},
        {"face": True, "child_body": True},
        {"face": "child_body"},
        {"view": "back"},
    ],
)
def test_people_views_reject_ambiguous_or_false_evidence(item: dict) -> None:
    with pytest.raises(ValidationError):
        PeopleInFrame.model_validate({"views": [item]})


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("文胸75AA码", "文胸75AA码"),
        ("文胸75BB码", "文胸75BB码"),
        ("文胸75CC码", "文胸75CC码"),
        ("文胸75DD码", "文胸75DD码"),
        ("文胸75EE码", "文胸75EE码"),
        ("文胸75FF码", "文胸75FF码"),
        ("文胸75GG码", "文胸75GG码"),
        ("文胸75HH码", "文胸75HH码"),
        ("80DD", "80DD"),
        ("卫衣XXXXL码", "卫衣XXXXL码"),
        ("卫衣XXXXXL码", "卫衣XXXXXL码"),
        ("卫衣2XL码", "卫衣2XL码"),
        ("卫衣3XL码", "卫衣3XL码"),
        ("卫衣4XL码", "卫衣4XL码"),
        ("卫衣5XL码", "卫衣5XL码"),
        ("卫衣6XL码", "卫衣6XL码"),
        ("卫衣7XL码", "卫衣7XL码"),
        ("卫衣8XL码", "卫衣8XL码"),
    ],
)
def test_type_summary_extended_sizes(tag: str, expected: str) -> None:
    assert summary_candidates([[tag]]) == ([expected] if expected else [])


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("3M胶带", ""),
        ("#3M胶带", ""),
        ("＃３Ｍ胶带", ""),
        ("AB3D模型", ""),
        ("3DAB模型", ""),
        ("#PacSun品牌", ""),
        ("Xbox360主机", ""),
        ("3M", ""),
        ("3D打印", "3D打印"),
        ("4K电视", "4K电视"),
        ("5G手机", "5G手机"),
        ("100ML饮料", "100ML饮料"),
        ("20W充电器", "20W充电器"),
        ("12V电源", "12V电源"),
        ("500G食品", "500G食品"),
        ("10CM尺", "10CM尺"),
        ("30MM螺丝", "30MM螺丝"),
        ("2000MAH电池", "2000MAH电池"),
        ("LED绘画板", "LED绘画板"),
        ("3D", "3D"),
        ("500G", "500G"),
    ],
)
def test_type_summary_brands_and_specs(tag: str, expected: str) -> None:
    assert summary_candidates([[tag]]) == ([expected] if expected else [])


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("两个人出镜", "多人出镜"),
        ("至少2人出镜", "多人出镜"),
        ("2-3人出镜", "多人出镜"),
        ("2~3人出镜", "多人出镜"),
        ("2至3人出镜", "多人出镜"),
        ("2到3人出镜", "多人出镜"),
        ("三个人出镜", "多人出镜"),
        ("多个人出镜", "多人出镜"),
        ("\u0085至少２\u0085个人出镜\u0085", "多人出镜"),
        ("2\ufeff~\u30003人出镜", "多人出镜"),
        ("2\u001c到\t3人出镜", "多人出镜"),
        ("1人出镜", "1人出镜"),
        ("至少1人出镜", "至少1人出镜"),
        ("1到3人出镜", "1到3人出镜"),
        ("#两个人出镜", "#两个人出镜"),
    ],
)
def test_type_summary_person_counts(tag: str, expected: str) -> None:
    assert summary_candidates([[tag]]) == ([expected] if expected else [])


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (["带货", "直播带货"], ["直播带货"]),
        (["拍卖", "竞价拍卖"], ["竞价拍卖"]),
        (["带货", "产品展示"], ["带货", "产品展示"]),
        (["拍卖", "商店"], ["拍卖", "商店"]),
        (["直播带货", "带货"], ["直播带货", "带货"]),
        (["竞价拍卖", "拍卖"], ["竞价拍卖", "拍卖"]),
    ],
)
def test_sales_modes_can_only_be_replaced_by_their_specific_mode(
    tags: list[str], expected: list[str]
) -> None:
    decision = SummaryDecision(redundant_drops=[RedundantDrop(drop_id=0, keep_id=1)])
    assert decision.apply(tags) == expected
