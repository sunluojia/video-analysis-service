import pytest

from video_analysis.modules.analysis.job.summary_selector import (
    RedundantDrop,
    SummaryDecision,
    apply_summary_decision,
)


def test_summary_decision_only_deletes_and_preserves_order() -> None:
    candidates = ("#随手发", "发型教程", "编发教学", "黑人女性", "＃临时话题", "室内", "#农场")
    decision = SummaryDecision(
        redundant_drops=[RedundantDrop(drop_id=2, keep_id=1)],
        noise_topic_ids=[0, 4],
    )

    result = apply_summary_decision(candidates, decision)

    assert result == ["发型教程", "黑人女性", "室内", "#农场"]
    assert set(result) < set(candidates)


def test_empty_decision_keeps_ordinary_tags_and_distinct_topics() -> None:
    candidates = ["化妆", "发型教程", "黑人女性", "室内", "日常", "身材偏壮", "#农场"]

    assert apply_summary_decision(candidates, SummaryDecision()) == candidates


def test_same_text_topics_yield_to_ordinary_labels_regardless_of_case_or_prefix() -> None:
    candidates = ["#农场", "滤镜", "农场", "＃农场", "＃asmr", "ASMR", "#宠物", "＃宠物"]

    assert apply_summary_decision(candidates, SummaryDecision()) == [
        "滤镜",
        "农场",
        "ASMR",
        "#宠物",
    ]


def test_topic_kept_when_matching_ordinary_label_was_deleted() -> None:
    candidates = ["农场", "#农场"]
    decision = SummaryDecision(redundant_drops=[RedundantDrop(drop_id=0, keep_id=1)])

    assert apply_summary_decision(candidates, decision) == ["#农场"]


@pytest.mark.parametrize(
    ("decision", "field"),
    [
        (SummaryDecision(redundant_drops=[RedundantDrop(drop_id=-1, keep_id=1)]), "drop_id"),
        (SummaryDecision(redundant_drops=[RedundantDrop(drop_id=2, keep_id=1)]), "drop_id"),
        (SummaryDecision(redundant_drops=[RedundantDrop(drop_id=0, keep_id=-1)]), "keep_id"),
        (SummaryDecision(redundant_drops=[RedundantDrop(drop_id=0, keep_id=2)]), "keep_id"),
        (SummaryDecision(noise_topic_ids=[-1]), "noise_topic_id"),
        (SummaryDecision(noise_topic_ids=[2]), "noise_topic_id"),
    ],
)
def test_out_of_range_ids_are_rejected(decision: SummaryDecision, field: str) -> None:
    with pytest.raises(ValueError, match=rf"^{field} .* outside the candidate range"):
        apply_summary_decision(["农场", "#农场"], decision)


def test_self_deletion_is_rejected() -> None:
    decision = SummaryDecision(redundant_drops=[RedundantDrop(drop_id=0, keep_id=0)])

    with pytest.raises(ValueError, match="drop_id 0 cannot equal keep_id"):
        apply_summary_decision(["农场"], decision)


@pytest.mark.parametrize(
    ("decision", "keep_id"),
    [
        (
            SummaryDecision(
                redundant_drops=[
                    RedundantDrop(drop_id=0, keep_id=1),
                    RedundantDrop(drop_id=1, keep_id=2),
                ]
            ),
            1,
        ),
        (
            SummaryDecision(
                redundant_drops=[
                    RedundantDrop(drop_id=0, keep_id=1),
                    RedundantDrop(drop_id=1, keep_id=0),
                ]
            ),
            0,
        ),
        (
            SummaryDecision(
                redundant_drops=[RedundantDrop(drop_id=0, keep_id=1)], noise_topic_ids=[1]
            ),
            1,
        ),
    ],
)
def test_keep_id_cannot_be_deleted(decision: SummaryDecision, keep_id: int) -> None:
    with pytest.raises(ValueError, match=rf"keep_id {keep_id} is also marked for deletion"):
        apply_summary_decision(["农场", "#农场", "田园"], decision)


def test_noise_ids_cannot_delete_ordinary_labels() -> None:
    decision = SummaryDecision(noise_topic_ids=[0])

    with pytest.raises(ValueError, match="noise_topic_id 0 must refer to a topic"):
        apply_summary_decision(["农场", "#农场"], decision)


def test_empty_candidates_accept_an_empty_decision() -> None:
    assert apply_summary_decision([], SummaryDecision()) == []


def test_empty_candidates_reject_any_deletion() -> None:
    with pytest.raises(ValueError, match="noise_topic_id 0 is outside the candidate range"):
        apply_summary_decision([], SummaryDecision(noise_topic_ids=[0]))
