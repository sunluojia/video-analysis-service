"""模型输出的分析结果，以及结果校验、声音分类和合并规则。"""

import json
import re
import unicodedata
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator

from video_analysis.modules.analysis.job.tag_rules import (
    PersonFrameView,
    apply_child_rules,
    build_summary_candidates,
    is_disallowed_tag,
    project_people_tags,
)


class Sound(StrEnum):
    SPEECH = "speech"
    MUSIC = "music"
    AMBIENT = "ambient"
    SILENCE = "silence"


_SOUND_LABELS = {
    Sound.SPEECH: "口播",
    Sound.MUSIC: "纯音乐",
    Sound.AMBIENT: "无口播",
    Sound.SILENCE: "无口播",
}
_SIZE_WORDS = {
    "small": "小号",
    "medium": "中号",
    "large": "大号",
    "extra small": "加小号",
    "extra large": "加大号",
    "one size": "均码",
    "onesize": "均码",
}


def _size_label(value: str) -> str:
    """只改显示形式，结构化尺码保留原文和制式。"""
    text = unicodedata.normalize("NFKC", value).strip()
    token = re.sub(r"[-_\s]+", " ", text).casefold()
    token = re.sub(r"^(?:size|尺码)\s*:?\s*", "", token)
    if token in _SIZE_WORDS:
        return _SIZE_WORDS[token]
    code = token.replace(" ", "").removesuffix("码")
    if re.fullmatch(r"[xsml]|x{1,4}[sl]|[2-6]x[sl]|\d{2,3}[a-j]{1,2}", code):
        return f"{code.upper()}码"
    if re.fullmatch(r"(?:加小|小|中|大|加大|特大)号|均码|\d{1,3}码", token):
        return token
    return ""


class Listening(BaseModel):
    sounds: list[Sound] = Field(
        description="出现的声音类型：speech 口播或讲话，music 音乐，ambient 环境声，silence 静音"
    )
    transcript: str = Field(default="", description="讲话内容原文，没有讲话时为空")

    @field_validator("sounds", mode="before")
    @classmethod
    def known_sounds(cls, value: object) -> object:
        """认不出的声音类型丢掉，不让整段听音失败。"""
        return [item for item in value if item in Sound] if isinstance(value, list) else value


def merge_listening(parts: Sequence[Listening]) -> Listening:
    """按时间顺序合并各音频段；只要有其他声音，就不再标记为静音。无音频时结果为空。"""
    sounds = list(dict.fromkeys(sound for part in parts for sound in part.sounds))
    if len(sounds) > 1 and Sound.SILENCE in sounds:
        sounds.remove(Sound.SILENCE)
    transcript = "\n".join(part.transcript for part in parts if part.transcript)
    return Listening(sounds=sounds, transcript=transcript)


class Sourced(BaseModel):
    """模型给出的判断及其来源，供人工核对。"""

    frame_indices: list[int] = Field(
        default_factory=list, description="依据所在的图片序号，从 0 开始"
    )
    transcript_quote: str = Field(
        default="", description="作为依据的讲话原文，逐字摘录，没有则为空"
    )
    evidence: str = Field(description="简要说明判断依据")


class ProductSize(Sourced):
    value: str = Field(
        description="包装、吊牌文字或口述中与该商品明确对应的原始尺码标记，例如 XL、large，不翻译"
    )


class Product(Sourced):
    name: str = Field(description="有直接依据的简短中文品类，不含品牌、型号、颜色等修饰")
    category: str = Field(default="", description="商品品类，与 name 相同")
    brand: str = Field(default="", description="证据中的原始品牌拼写，无法确认时为空")
    original_name: str = Field(default="", description="完整的中英文品名原文")
    sizes: list[ProductSize] = Field(
        default_factory=list, description="与该商品明确对应的尺码，不从人物外观推测"
    )


class TopicTranslation(BaseModel):
    topic: str = Field(description="发布话题原文")
    translation: str = Field(description="话题的中文翻译")


class AgeGroup(StrEnum):
    UP_TO_24 = "24岁及以下"
    FROM_25_TO_34 = "25-34岁"
    FROM_35_TO_44 = "35-44岁"
    FROM_45_TO_54 = "45-54岁"
    FROM_55 = "55岁+"


class SkinTone(StrEnum):
    VERY_FAIR = "极白肤色"
    LIGHT_FAIR = "偏白肤色"
    FAIR = "白肤色"
    FAIR_YELLOW = "白中偏黄肤色"
    LIGHT_YELLOW = "浅黄肤色"
    YELLOW = "黄肤色"
    DEEP_YELLOW = "深黄肤色"
    LIGHT_DARK = "浅黑肤色"
    DARK = "偏黑肤色"
    DEEP_DARK = "深黑肤色"
    NEUTRAL = "中性肤色"


_AGE = re.compile(r"\d+(?:-\d+)?岁(?:\+|左右|以上|以下|及以上|及以下)?")
_TOPIC_PREFIXES = ("#", "＃")
_TAG_ALIASES = {
    "肢体出镜": "仅肢体出镜",
    "男性呈现": "男性",
    "女性呈现": "女性",
    "中性呈现": "中性",
}
_NEGATIVE_PREFIXES = (
    "无",
    "没有",
    "未见",
    "采样未",
    "未观察到",
    "未发现",
    "没看到",
    "看不清",
    "不确定",
    "不明确",
    "未知",
    "不详",
    "不适用",
    "未能判断",
    "难以判断",
    "证据不足",
    "疑似",
    "可能",
    "待确认",
)
_BUSINESS_ABSENCE_TAGS = {"无人出镜", "无口播"}
DURATION_PREFIX = "视频时长"
"""不统计时长：模型给出的时长标签一律丢掉。"""


class Appearance(BaseModel):
    frame_index: int = Field(description="这项观察的画面序号，从 0 开始")
    age_group: str | None = Field(
        None,
        description=f"清晰人脸支持的外观年龄段，优先用 {'、'.join(AgeGroup)}，无法区分时为 null",
    )
    skin_tone: str | None = Field(
        None,
        description=f"画面中清楚可见的皮肤色调，优先用 {'、'.join(SkinTone)}，"
        "有严重色偏或证据不足时为 null",
    )
    evidence: str = Field(default="", description="简述帧内人物位置及年龄段或肤色的可见依据")

    @field_validator("age_group", "skin_tone", mode="before")
    @classmethod
    def blank_as_none(cls, value: object) -> object:
        """模型写什么都保留，空白当作没给出。"""
        return (value.strip() or None) if isinstance(value, str) else value


class PeopleInFrame(BaseModel):
    frame_index: int | None = Field(
        default=None, description="可计数人数最多的可靠画面序号，从 0 开始"
    )
    views: list[PersonFrameView] = Field(
        description="同一帧每人只记一次。face 表示清晰人脸。"
        "child_body 表示未露脸但清晰可辨的真人小孩身形或背影。成人只凭清晰人脸计数。"
    )
    count_uncertain: bool = Field(
        default=False, description="仅当该帧明确可计数至少两人，但无法可靠数清全部人数时为 true"
    )


class Recognition(BaseModel):
    tags: list[str] = Field(
        description="有画面或声音依据的视频标签，不照搬发布话题。人脸出镜和人数标签由 people 生成"
    )
    people: PeopleInFrame | None = Field(
        default=None, description="每次识别都返回同帧的可计数人物证据，无可计数人物时返回空 views"
    )
    appearances: list[Appearance] = Field(
        default_factory=list,
        description="单独核查肤色和外观年龄段，不作为出镜人数依据；无依据时为空",
    )
    products: list[Product] = Field(
        default_factory=list, description="视频中清晰出现或口播推荐的商品"
    )
    summary: str = Field(description="视频内容摘要")
    topic_translations: list[TopicTranslation] = Field(
        default_factory=list, description="发布话题的翻译，与识别标签分开"
    )

    @field_validator("appearances", "topic_translations", mode="before")
    @classmethod
    def decode_list_argument(cls, value: object) -> object:
        """兼容模型把列表写成 JSON 字符串，或在最后一个完整对象后漏写右方括号。"""
        if not isinstance(value, str) or not (text := value.strip()).startswith("["):
            return value
        if text.endswith("}"):
            text += "]"
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return value

    def published_topic_tags(self) -> list[str]:
        translations = (
            item.translation.strip().lstrip("#＃").strip() for item in self.topic_translations
        )
        return [f"#{text}" for text in translations if text]

    def appearance_tags(self) -> list[str]:
        """画面里看到的年龄段和肤色；早期结果直接写在标签里，一并认出来。"""
        values = self.tags + [
            value
            for observation in self.appearances
            for value in (observation.age_group, observation.skin_tone)
            if value is not None
        ]
        return list(
            dict.fromkeys(
                tag for value in values if (tag := _normalize_tag(value)) and _is_appearance(tag)
            )
        )

    def filter_people_evidence(self, frame_count: int) -> None:
        people = self.people
        if (
            people
            and people.views
            and (people.frame_index is None or not 0 <= people.frame_index < frame_count)
        ):
            self.people = PeopleInFrame(views=[])

    def tags_with_people_evidence(self) -> list[str]:
        """出镜人数和人脸标签由同帧证据生成。"""
        people = self.people
        people_tags = (
            project_people_tags(people.views, people.count_uncertain)
            if people and people.frame_index is not None and people.frame_index >= 0
            else []
        )
        replaced = {"人脸出镜"}
        if people_tags:
            replaced.update(("仅肢体出镜", "无人出镜"))
        tags = [
            tag
            for value in self.tags
            if (tag := _normalize_tag(value)) and tag not in replaced and not _is_people_count(tag)
        ]
        return [*tags, *people_tags]

    def display_tags(self, listening: Listening) -> list[str]:
        """合并识别、外观、商品和独立听音结论，作者话题放在最后。"""
        tags = [
            tag
            for tag in self.tags_with_people_evidence()
            if tag not in _SOUND_LABELS.values()
            and not _size_label(tag)
            and not _is_appearance(tag)
        ]
        tags.extend(self.appearance_tags())
        for product in self.products:
            if (name := _normalize_tag(product.name)) and not is_disallowed_tag(name):
                tags.append(name)
                tags.extend(
                    f"{name}{label}" for size in product.sizes if (label := _size_label(size.value))
                )
        for sound, label in _SOUND_LABELS.items():
            if sound in listening.sounds:
                tags.append(label)
                break
        tags.extend(self.published_topic_tags())
        return build_summary_candidates([apply_child_rules(tags)])


def _normalize_tag(value: str) -> str | None:
    """规范标签写法，去掉时长及没有明确结论的识别标签。"""
    value = value.strip()
    prefix = value[:1] if value.startswith(_TOPIC_PREFIXES) else ""
    tag = value[len(prefix) :].strip()
    tag = _TAG_ALIASES.get(tag, tag)
    if not tag or tag.startswith(DURATION_PREFIX):
        return None
    if tag.startswith(_NEGATIVE_PREFIXES) and tag not in _BUSINESS_ABSENCE_TAGS:
        return None
    return prefix + tag


def _is_people_count(tag: str) -> bool:
    return not tag.startswith(_TOPIC_PREFIXES) and tag != "无人出镜" and tag.endswith("人出镜")


def _is_appearance(tag: str) -> bool:
    """像年龄段（如“25-34岁”“30岁左右”）或肤色（以“肤色”结尾）的标签。"""
    return not tag.startswith(_TOPIC_PREFIXES) and (
        bool(_AGE.fullmatch(tag)) or tag.endswith("肤色")
    )
