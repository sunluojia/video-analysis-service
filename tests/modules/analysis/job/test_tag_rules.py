import pytest

from video_analysis.modules.analysis.job.tag_rules import (
    PersonFrameView,
    apply_child_rules,
    build_summary_candidates,
    is_disallowed_tag,
    project_people_tags,
)


@pytest.mark.parametrize(
    "tag",
    ["#ASMR", "＃aSmR", "AsMr", "vlog", "VLOG", "卫衣XL码", "内衣XL码", "滤镜", "#农场", "第2季"],
)
def test_allowed_tags_are_kept(tag: str) -> None:
    assert not is_disallowed_tag(tag)


@pytest.mark.parametrize(
    "tag",
    [
        "#GymReape",
        "#Cotton On",
        "M",
        "XL",
        "Café",
        "#vlog",
        "#Uber Eats外卖",
        "＃Uber Eats外卖",
        "#《Quiet on the Creek》",
        "滤镜✨",
        "#农场🇨🇳",
        "教程1️⃣",
        "#宠物👨‍👩‍👧",
    ],
)
def test_english_and_emoji_tags_are_disallowed(tag: str) -> None:
    assert is_disallowed_tag(tag)


@pytest.mark.parametrize("child_tag", ["小孩", "婴幼儿", "幼儿", "儿童", "青少年"])
def test_child_tags_add_age_and_drop_standalone_counts(child_tag: str) -> None:
    tags = ["滤镜", "1个小孩", child_tag, "2个小孩", "3个小孩", "12个小孩"]

    assert apply_child_rules(tags) == ["滤镜", child_tag, "24岁及以下"]


def test_child_rules_keep_existing_age_once() -> None:
    tags = ("24岁及以下", "儿童", "青少年")

    assert apply_child_rules(tags) == list(tags)


def test_child_counts_alone_do_not_add_age() -> None:
    tags = ["1个小孩", "2个小孩", "2个小孩玩耍", "没有小孩"]

    assert apply_child_rules(tags) == ["2个小孩玩耍", "没有小孩"]


@pytest.mark.parametrize(
    ("views", "count_uncertain", "expected"),
    [
        ([], False, []),
        ([], True, []),
        ([PersonFrameView.FACE], False, ["人脸出镜", "1人出镜"]),
        ([PersonFrameView.CHILD_BODY], False, ["1人出镜"]),
        ([PersonFrameView.CHILD_BODY], True, ["1人出镜"]),
        ([PersonFrameView.FACE, PersonFrameView.CHILD_BODY], False, ["人脸出镜", "2人出镜"]),
        ([PersonFrameView.FACE, PersonFrameView.CHILD_BODY], True, ["人脸出镜", "多人出镜"]),
        ([PersonFrameView.CHILD_BODY, PersonFrameView.CHILD_BODY], True, ["多人出镜"]),
        ([PersonFrameView.FACE] * 3, False, ["人脸出镜", "3人出镜"]),
    ],
)
def test_project_people_tags_from_same_frame(
    views: list[PersonFrameView], count_uncertain: bool, expected: list[str]
) -> None:
    assert project_people_tags(views, count_uncertain) == expected


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (["2人出镜"], ["2人出镜"]),
        (["1人出镜", "2人出镜"], ["1人出镜", "2人出镜"]),
        (["2人出镜", "3人出镜"], ["多人出镜"]),
        (["1人出镜", "2人出镜", "3人出镜"], ["1人出镜", "多人出镜"]),
        (["多人出镜", "2人出镜"], ["多人出镜"]),
        (["1人出镜", "多人出镜", "2人出镜"], ["1人出镜", "多人出镜"]),
        (["2人出镜", "2人出镜"], ["2人出镜"]),
        (["多人出镜", "多人出镜"], ["多人出镜"]),
        (["10人出镜", "日常", "多人出镜", "1人出镜"], ["多人出镜", "日常", "1人出镜"]),
    ],
)
def test_summary_merges_distinct_multiple_people_tags(tags: list[str], expected: list[str]) -> None:
    assert build_summary_candidates([[tag] for tag in tags]) == expected


def test_summary_filters_fallback_scenes_and_keeps_original_tags_in_order() -> None:
    video_tags = [
        ["   ", " #农场 ", "其它户外", "其它室内", "动物出镜", "#GymReape", "成人背影出镜"],
        ["＃aSmR", "其他户外", "其他室内", "其它室内场景", "  农场 ", "农场", "#农场"],
        ["人脸出镜", "仅肢体出镜", "无人出镜", "0人出镜", "有2人出镜", "#猫咪出镜", "卫衣XL码"],
    ]

    assert build_summary_candidates(video_tags) == [
        "动物出镜",
        "其它室内场景",
        "农场",
        "人脸出镜",
        "仅肢体出镜",
        "无人出镜",
        "卫衣XL码",
        "#农场",
        "＃aSmR",
        "#猫咪出镜",
    ]
