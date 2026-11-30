import pytest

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
        (["1人出镜", "2人出镜"], ["1人出镜", "2人出镜"]),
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
    candidates = ["#农场", "滤镜", "农场", "＃农场", "＃asmr", "ASMR", "#宠物", "＃宠物"]

    assert SummaryDecision().apply(candidates) == ["滤镜", "农场", "ASMR", "#宠物"]
    deleted_label = SummaryDecision(redundant_drops=[RedundantDrop(drop_id=0, keep_id=1)])
    assert deleted_label.apply(["农场", "#农场"]) == ["#农场"]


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
