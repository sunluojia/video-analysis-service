"""视频标签过滤、投影与汇总候选规则。"""

import re
import unicodedata
from collections.abc import Sequence
from enum import StrEnum

_TOPIC_PREFIXES = ("#", "＃")
_GENERIC_SCENES = {"其它户外", "其它室内", "其他户外", "其他室内"}
_FACE_TAG = "人脸出镜"
_MULTIPLE_PEOPLE_TAG = "多人出镜"
_SCREEN_TAGS = {_FACE_TAG, "仅肢体出镜", "无人出镜", "动物出镜", _MULTIPLE_PEOPLE_TAG}
_PERSON_COUNT = re.compile(r"[1-9][0-9]*人出镜")
_CHILD_COUNT = re.compile(r"\d+个小孩")
_CHILD_TAGS = {"小孩", "婴幼儿", "幼儿", "儿童", "青少年"}
_CHILD_AGE_TAG = "24岁及以下"

_EMOJI = re.compile(
    r"[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\u200D\uFE0F\u20E3]"
)
_CJK = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]")


def _has_latin(text: str) -> bool:
    return any(ch.isalpha() and "LATIN" in unicodedata.name(ch, "") for ch in text)


class PersonFrameView(StrEnum):
    """同一帧内每个人可用于计数的画面依据。"""

    FACE = "face"
    CHILD_BODY = "child_body"


def is_disallowed_tag(tag: str) -> bool:
    """过滤 Emoji、纯英文标签及含英文字母的话题。"""
    if _EMOJI.search(tag):
        return True

    is_topic = tag.startswith(_TOPIC_PREFIXES)
    body = tag[1:] if is_topic else tag
    folded = body.casefold()
    if folded == "asmr" or (folded == "vlog" and not is_topic):
        return False
    return _CJK.search(body) is None or (is_topic and _has_latin(body))


def apply_child_rules(tags: Sequence[str]) -> list[str]:
    """移除独立小孩数量，按肯定标签补齐年龄段。"""
    result = [tag for tag in tags if not _CHILD_COUNT.fullmatch(tag)]
    if not _CHILD_TAGS.isdisjoint(result) and _CHILD_AGE_TAG not in result:
        result.append(_CHILD_AGE_TAG)
    return result


def project_people_tags(
    views: Sequence[PersonFrameView], count_uncertain: bool = False
) -> list[str]:
    """把同帧可计数的人物依据投影为出镜标签。"""
    count = len(views)
    if count == 0:
        return []

    tags = [_FACE_TAG] if PersonFrameView.FACE in views else []
    tags.append(_MULTIPLE_PEOPLE_TAG if count >= 2 and count_uncertain else f"{count}人出镜")
    return tags


def _merge_people_counts(tags: list[str]) -> list[str]:
    multiple_tags = [
        tag
        for tag in tags
        if tag == _MULTIPLE_PEOPLE_TAG or (tag != "1人出镜" and _PERSON_COUNT.fullmatch(tag))
    ]
    if len(multiple_tags) < 2:
        return tags

    first, *others = multiple_tags
    dropped = set(others)
    return [_MULTIPLE_PEOPLE_TAG if tag == first else tag for tag in tags if tag not in dropped]


def build_summary_candidates(video_tags: Sequence[Sequence[str]]) -> list[str]:
    """保序整理各视频标签，将话题放在普通标签之后。"""
    unique_tags = dict.fromkeys(tag.strip() for tags in video_tags for tag in tags)
    labels: list[str] = []
    topics: list[str] = []
    for tag in unique_tags:
        if not tag or tag in _GENERIC_SCENES or is_disallowed_tag(tag):
            continue
        if tag.startswith(_TOPIC_PREFIXES):
            topics.append(tag)
        elif not tag.endswith("出镜") or tag in _SCREEN_TAGS or _PERSON_COUNT.fullmatch(tag):
            labels.append(tag)
    return [*_merge_people_counts(labels), *topics]
