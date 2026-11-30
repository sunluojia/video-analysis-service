"""汇总模型的删减契约与执行规则。"""

from collections.abc import Sequence

from pydantic import BaseModel, Field

_TOPIC_PREFIXES = ("#", "＃")


class RedundantDrop(BaseModel):
    drop_id: int
    keep_id: int


class SummaryDecision(BaseModel):
    redundant_drops: list[RedundantDrop] = Field(default_factory=list)
    noise_topic_ids: list[int] = Field(default_factory=list)


def _validate_id(candidate_id: int, field: str, count: int) -> None:
    if not 0 <= candidate_id < count:
        raise ValueError(f"{field} {candidate_id} is outside the candidate range [0, {count})")


def _model_dropped_ids(candidates: Sequence[str], decision: SummaryDecision) -> set[int]:
    count = len(candidates)
    dropped_ids: set[int] = set()
    keep_ids: set[int] = set()
    for drop in decision.redundant_drops:
        _validate_id(drop.drop_id, "drop_id", count)
        _validate_id(drop.keep_id, "keep_id", count)
        if drop.drop_id == drop.keep_id:
            raise ValueError(f"drop_id {drop.drop_id} cannot equal keep_id")
        dropped_ids.add(drop.drop_id)
        keep_ids.add(drop.keep_id)

    for topic_id in decision.noise_topic_ids:
        _validate_id(topic_id, "noise_topic_id", count)
        if not candidates[topic_id].startswith(_TOPIC_PREFIXES):
            raise ValueError(f"noise_topic_id {topic_id} must refer to a topic")
        dropped_ids.add(topic_id)

    if conflicts := keep_ids & dropped_ids:
        raise ValueError(f"keep_id {min(conflicts)} is also marked for deletion")
    return dropped_ids


def apply_summary_decision(candidates: Sequence[str], decision: SummaryDecision) -> list[str]:
    """按编号执行删减，并去掉与保留标签同文重复的话题。"""
    dropped_ids = _model_dropped_ids(candidates, decision)
    kept_labels = {
        tag.casefold()
        for idx, tag in enumerate(candidates)
        if idx not in dropped_ids and not tag.startswith(_TOPIC_PREFIXES)
    }
    seen_topics: set[str] = set()
    result: list[str] = []
    for idx, tag in enumerate(candidates):
        if idx in dropped_ids:
            continue
        if tag.startswith(_TOPIC_PREFIXES):
            key = tag[1:].casefold()
            if key in kept_labels or key in seen_topics:
                continue
            seen_topics.add(key)
        result.append(tag)
    return result
