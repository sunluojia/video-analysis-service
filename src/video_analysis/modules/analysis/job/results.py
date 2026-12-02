"""模型输出的分析结果，以及结果校验、声音分类和合并规则。"""

import json
import re
import unicodedata
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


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
_UNSURE = ("无法", "未知", "不确定")
"""“无法判断肤色”这类没下结论的值不当标签。"""
DURATION_PREFIX = "视频时长"
"""不统计时长：模型给出的时长标签一律丢掉。"""
TOPIC_PREFIXES = ("#", "＃")
FACE_TAG = "人脸出镜"
MULTIPLE_PEOPLE_TAG = "多人出镜"
_PERSON_COUNT = re.compile(r"[1-9]\d*人出镜")
_SPECIFIC_SALES_TAGS = {"带货": "直播带货", "拍卖": "竞价拍卖"}
_PRESENCE_STATE_TAGS = frozenset({FACE_TAG, "仅肢体出镜", "无人出镜"})
_ASCII_LETTER = re.compile(r"[A-Za-z]")
_ALPHANUMERIC_TOKEN = re.compile(r"[0-9A-Za-z]+")
# Match the frontend whitespace set, including NEL and BOM.
_TAG_WHITESPACE = (
    "\x09\x0a\x0b\x0c\x0d\x1c\x1d\x1e\x1f \x85\xa0\u1680"
    "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
    "\u2028\u2029\u202f\u205f\u3000\ufeff"
)
_TAG_SPACE = re.compile(f"[{_TAG_WHITESPACE}]")
_CJK_CHAR = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_CHINESE_COUNTS = "零〇一二两兩三四五六七八九十百千万萬亿億壹贰貳叁參肆伍陆陸柒捌玖拾佰仟廿卅卌"
_COUNT_QUALIFIER = r"(?:\+|(?:及|或|及其)?以上|起)?"
_PERSON_NUMBER = rf"(?:[0-9]+|[{_CHINESE_COUNTS}]+)"
_SUMMARY_PERSON_COUNT = re.compile(
    rf"(?:至少)?({_PERSON_NUMBER}|多)(?:[-~～–—至到]{_PERSON_NUMBER})?"
    rf"{_COUNT_QUALIFIER}个?人{_COUNT_QUALIFIER}出镜"
)
_ADOPTED_LATIN = frozenset(
    "XS XXS S M L XL XXL XXXL XXXXL XXXXXL AA EE FF GG HH "  # noqa: SIM905
    "US UK EU JP CN CM MM ML KG KW MAH RPM W V A G K OZ LB PCS "
    "LED LCD OLED RGB USB HDMI SD TF WIFI UV SPF PA PH DIY AI AR VR HD GPS NFC APP PC TV "
    "CPU GPU SSD RAM ABS PVC PU TPU EVA PE PP PET PS BBQ ASMR KTV VIP IP COS JK DK LO OL "
    "INS BB CC DD VC VE VA AHA BHA PDRN NMN DHA EPA".split()
)
_BRA_SIZE = re.compile(r"[0-9]+([A-H])\1?")
_ADOPTED_ALPHANUMERIC = re.compile(
    r"(?:[2-8]XL|3D|4K|5G|Y2K|Q10|B12|D3|K2|SPF[0-9]+|"
    r"[0-9]+(?:CM|MM|ML|KG|KW|MAH|RPM|W|V|A|G|OZ|LB|PCS))"
)


def _has_untranslated_latin(body: str) -> bool:
    if any(
        not char.isascii() and char.isalpha() and unicodedata.name(char, "").startswith("LATIN ")
        for char in body
    ):
        return True
    if not _ASCII_LETTER.search(body):
        return False
    if not _CJK_CHAR.search(body):
        token = body.upper()
        return not (_BRA_SIZE.fullmatch(token) or _ADOPTED_ALPHANUMERIC.fullmatch(token))
    for match in _ALPHANUMERIC_TOKEN.finditer(body):
        token = match.group().upper()
        if (
            not _ASCII_LETTER.search(token)
            or token in _ADOPTED_LATIN
            or _BRA_SIZE.fullmatch(token)
            or _ADOPTED_ALPHANUMERIC.fullmatch(token)
        ):
            continue
        if len(token) != 1 or not (
            _CJK_CHAR.fullmatch(body[match.start() - 1 : match.start()])
            or _CJK_CHAR.fullmatch(body[match.end() : match.end() + 1])
        ):
            return True
    return False


def _normalize_typed_tag(tag: str) -> str:
    tag = tag.strip(_TAG_WHITESPACE)
    body = unicodedata.normalize("NFKC", tag).lstrip("#＃").strip(_TAG_WHITESPACE)
    if not body or _has_untranslated_latin(body):
        return ""
    if not tag.startswith(TOPIC_PREFIXES) and (
        match := _SUMMARY_PERSON_COUNT.fullmatch(_TAG_SPACE.sub("", body))
    ):
        count = match[1]
        if count.lstrip("0零〇") not in {"", "1", "一", "壹"}:
            return MULTIPLE_PEOPLE_TAG
    return tag


def _is_person_count(tag: str) -> bool:
    return tag == MULTIPLE_PEOPLE_TAG or bool(_PERSON_COUNT.fullmatch(tag))


def _is_protected_drop(drop_tag: str, keep_tag: str) -> bool:
    """保护独立属性，以及模型试图用无效候选替代的有效标签。"""
    dropped = drop_tag.strip()
    if dropped in _SPECIFIC_SALES_TAGS:
        return keep_tag.strip() != _SPECIFIC_SALES_TAGS[dropped]
    return (
        dropped in _SPECIFIC_SALES_TAGS.values()
        or _is_person_count(_normalize_typed_tag(dropped))
        or dropped in _PRESENCE_STATE_TAGS
        or (not _normalize_typed_tag(keep_tag) and bool(_normalize_typed_tag(dropped)))
    )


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


class PersonView(StrEnum):
    """同一帧里一个人可用于计数的依据。"""

    FACE = "face"
    CHILD_BODY = "child_body"


class PeopleInFrame(BaseModel):
    frame_index: int | None = Field(
        default=None, description="可计数人数最多的可靠画面序号，从 0 开始"
    )
    views: list[PersonView] = Field(
        default_factory=list,
        description="同一帧每人只记一次。face 表示清晰人脸。"
        "child_body 表示未露脸但清晰可辨的真人小孩身形或背影。成人只凭清晰人脸计数。",
    )
    count_uncertain: bool = Field(
        default=False, description="仅当该帧明确可计数至少两人，但无法可靠数清全部人数时为 true"
    )

    @field_validator("views", mode="before")
    @classmethod
    def decode_view_objects(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        views = []
        for item in value:
            if isinstance(item, dict) and len(item) == 1:
                key, evidence = next(iter(item.items()))
                if key == "view" and isinstance(evidence, str) and evidence in PersonView:
                    item = evidence
                elif key in PersonView and (
                    evidence is True or (type(evidence) is int and evidence == 1)
                ):
                    item = key
            views.append(item)
        return views

    def tags(self) -> list[str]:
        """出镜和人数标签：有清晰人脸时加“人脸出镜”，人数数不清时用“多人出镜”。"""
        count = len(self.views)
        if self.frame_index is None or count == 0:
            return []
        face = [FACE_TAG] if PersonView.FACE in self.views else []
        uncertain = count >= 2 and self.count_uncertain
        return [*face, MULTIPLE_PEOPLE_TAG if uncertain else f"{count}人出镜"]


class Recognition(BaseModel):
    tags: list[str] = Field(
        description="有画面或声音依据的视频标签，不照搬发布话题。人脸出镜和人数标签由 people 生成"
    )
    people: PeopleInFrame = Field(
        description="每次识别都返回同帧的可计数人物证据，无可计数人物时返回空 views"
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

    @field_validator("tags", "people", "appearances", "topic_translations", mode="before")
    @classmethod
    def decode_json_argument(cls, value: object) -> object:
        """兼容模型把列表或对象写成 JSON 字符串，或在最后一个完整对象后漏写右方括号。"""
        if not isinstance(value, str) or not (text := value.strip()).startswith(("[", "{")):
            return value
        if text.startswith("[") and text.endswith("}"):
            text += "]"
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return value

    def drop_unseen_evidence(self, frame_count: int) -> None:
        """丢掉指向不存在的画面、或没有结论和依据的人物观察。"""
        if self.people.frame_index is not None and not 0 <= self.people.frame_index < frame_count:
            self.people = PeopleInFrame()
        self.appearances = [
            item
            for item in self.appearances
            if 0 <= item.frame_index < frame_count
            and (item.age_group or item.skin_tone)
            and item.evidence.strip()
        ]

    def published_topic_tags(self) -> list[str]:
        translations = (
            item.translation.strip().lstrip("#＃").strip() for item in self.topic_translations
        )
        return [f"#{text}" for text in translations if text]

    def appearance_tags(self) -> list[str]:
        """画面里看到的年龄段和肤色；早期结果直接写在标签里，一并认出来。"""
        values = [tag for tag in self.tags if _is_appearance(tag)]
        values += [
            value
            for observation in self.appearances
            for value in (observation.age_group, observation.skin_tone)
            if value is not None
        ]
        return list(
            dict.fromkeys(
                value for value in values if _is_appearance(value) and not value.startswith(_UNSURE)
            )
        )

    def display_tags(self, listening: Listening) -> list[str]:
        """合并识别、出镜人数、外观、商品和独立听音结论，作者话题放在最后。"""
        people = self.people.tags()
        # 出镜人数只认 people 的同帧证据；数出了人，模型写的“无人出镜”等也不再保留。
        replaced = {FACE_TAG, "仅肢体出镜", "无人出镜"} if people else {FACE_TAG}
        tags = []
        topics = []
        for tag in map(str.strip, self.tags):
            if tag.startswith(TOPIC_PREFIXES):
                topics.append(tag)
            elif tag and tag not in replaced and not _derived(tag):
                tags.append(tag)
        tags += people
        tags += self.appearance_tags()
        for product in self.products:
            if name := product.name.strip():
                tags.append(name)
                for size in product.sizes:
                    if label := _size_label(size.value):
                        tags.append(f"{name}{label}")
        for sound, label in _SOUND_LABELS.items():
            if sound in listening.sounds:
                tags.append(label)
                break
        return list(dict.fromkeys([*tags, *topics, *self.published_topic_tags()]))


class RedundantDrop(BaseModel):
    drop_id: int = Field(description="要删掉的候选编号")
    keep_id: int = Field(description="与之同义、保留下来的候选编号")


class SummaryDecision(BaseModel):
    """作者汇总只做减法：按编号删掉同义重复的候选和噪声话题，其余候选原样保留。"""

    redundant_drops: list[RedundantDrop] = Field(default_factory=list)
    noise_topic_ids: list[int] = Field(
        default_factory=list,
        description="仅填原标签以 # 或 ＃ 开头的噪声话题编号。"
        "严禁填写普通标签编号。没有话题时填空数组。",
    )

    def apply(self, candidates: Sequence[str]) -> list[str]:
        """按编号删减候选，保护出镜属性、过滤无效外文及同文话题，并把带 # 标签放最后。"""
        noise = set(self.noise_topic_ids)
        dropped = {drop.drop_id for drop in self.redundant_drops}
        kept = {drop.keep_id for drop in self.redundant_drops}
        if not all(0 <= index < len(candidates) for index in dropped | kept | noise):
            raise ValueError("汇总结果的编号超出候选范围")
        if not all(candidates[index].startswith(TOPIC_PREFIXES) for index in noise):
            raise ValueError("汇总结果把普通标签当作噪声话题")
        if kept & noise or any(drop.drop_id == drop.keep_id for drop in self.redundant_drops):
            raise ValueError("汇总结果删掉了用来保留的候选")
        effective_drops = [
            drop
            for drop in self.redundant_drops
            if not _is_protected_drop(candidates[drop.drop_id], candidates[drop.keep_id])
        ]
        effective_dropped = {drop.drop_id for drop in effective_drops} | noise
        effective_kept = {drop.keep_id for drop in effective_drops}
        if effective_dropped & effective_kept:
            raise ValueError("汇总结果删掉了用来保留的候选")
        remaining = [
            normalized
            for index, tag in enumerate(candidates)
            if index not in effective_dropped and (normalized := _normalize_typed_tag(tag))
        ]
        labels = {tag.casefold() for tag in remaining if not tag.startswith(TOPIC_PREFIXES)}
        plain: list[str] = []
        topic_list: list[str] = []
        seen_plain: set[str] = set()
        seen_topics: set[str] = set()
        for tag in remaining:
            if tag.startswith(TOPIC_PREFIXES):
                topic = tag[1:].strip().casefold()
                if not topic or topic in labels or topic in seen_topics:
                    continue
                seen_topics.add(topic)
                topic_list.append(tag)
            else:
                if tag in seen_plain:
                    continue
                seen_plain.add(tag)
                plain.append(tag)
        return [*plain, *topic_list]


def summary_candidates(video_tags: Sequence[Sequence[str]]) -> list[str]:
    """仅整理达人类型汇总候选，保留话题和普通标签各自的原始顺序。"""
    unique = dict.fromkeys(
        normalized
        for tags in video_tags
        for tag in tags
        if (normalized := _normalize_typed_tag(tag))
    )
    return sorted(unique, key=lambda tag: tag.startswith(TOPIC_PREFIXES))


def _derived(tag: str) -> bool:
    """由程序另行给出的标签：声音、尺码、外观和出镜人数；时长不统计。"""
    return (
        tag in _SOUND_LABELS.values()
        or bool(_size_label(tag))
        or tag.startswith(DURATION_PREFIX)
        or _is_appearance(tag)
        or (tag.endswith("人出镜") and tag != "无人出镜")
    )


def _is_appearance(tag: str) -> bool:
    """像年龄段（如“25-34岁”“30岁左右”）或肤色（以“肤色”结尾）的标签。"""
    return bool(_AGE.fullmatch(tag)) or tag.endswith("肤色")
