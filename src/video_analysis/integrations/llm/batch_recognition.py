import json

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from video_analysis.modules.analysis.job.results import (
    Appearance,
    PeopleInFrame,
    Product,
    ProductSize,
    Recognition,
    TopicTranslation,
)
from video_analysis.modules.analysis.job.tag_rules import PersonFrameView

_VIEW_FIELDS = ("view", "view_type", "type", "visibility", "face_visibility")
_JSON_DECODER = json.JSONDecoder()


class RecognitionTool(Recognition):
    """Expose evidence as a required object in the Batch tool while reading legacy results."""

    model_config = ConfigDict(title="Recognition")
    people: PeopleInFrame = Field(description=Recognition.model_fields["people"].description)


def normalize_recognition(arguments: dict[str, object]) -> dict[str, object]:
    """Decode Bailian's transport shapes before validating the recognition result."""
    result = {**arguments, "people": _people(arguments.get("people"))}
    if "tags" in arguments:
        result["tags"] = _tags(arguments["tags"])
    if "tags" not in result and isinstance(result.get("summary"), str) and result["summary"]:
        result["tags"] = []
    if "summary" not in result and isinstance(result.get("tags"), list) and result["tags"]:
        result["summary"] = ""
    if "appearances" in arguments:
        appearances = Recognition.decode_list_argument(arguments["appearances"])
        result["appearances"] = _valid_items(Appearance, appearances)
    if "products" in arguments:
        result["products"] = _products(arguments["products"])
    if "topic_translations" in arguments:
        topics = Recognition.decode_list_argument(arguments["topic_translations"])
        result["topic_translations"] = _valid_items(TopicTranslation, topics)
    return result


def _tags(value: object) -> object:
    if isinstance(value, str):
        # Bailian can append free text after a complete tags array.
        try:
            parsed, _ = _JSON_DECODER.raw_decode(value.lstrip())
        except json.JSONDecodeError:
            return value
        if isinstance(parsed, list):
            value = parsed
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        return value[0]
    return value


def _people(raw: object) -> PeopleInFrame:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = None
    if not isinstance(raw, dict) or not isinstance(entries := raw.get("views"), list):
        return PeopleInFrame(views=[])
    frame = raw.get("frame_index")
    if type(frame) is not int or frame < 0:
        return PeopleInFrame(views=[])

    views = []
    seen_people = set()
    for entry in entries:
        if isinstance(entry, dict):
            entry_frame = entry.get("frame_index", frame)
            if type(entry_frame) is not int or entry_frame != frame:
                continue
            person_id = entry.get("person_id", entry.get("person_index"))
            view = _object_view(entry)
            if view is None:
                continue
            if type(person_id) in (int, str):
                if person_id in seen_people:
                    continue
                seen_people.add(person_id)
            views.append(view)
        elif isinstance(entry, str) and entry in PersonFrameView:
            views.append(PersonFrameView(entry))
    return PeopleInFrame(
        frame_index=frame, views=views, count_uncertain=raw.get("count_uncertain") is True
    )


def _object_view(entry: dict[str, object]) -> PersonFrameView | None:
    declared_views = [entry.get(field) for field in _VIEW_FIELDS]
    return next(
        (
            view
            for view in PersonFrameView
            if view in declared_views
            or entry.get(view) is True
            or entry.get(f"{view}_visible") is True
        ),
        None,
    )


def _products(items: object) -> list[Product]:
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list):
        return []
    products = [
        {**item, "sizes": _valid_items(ProductSize, item.get("sizes"))}
        for item in items
        if isinstance(item, dict)
    ]
    return _valid_items(Product, products)


def _valid_items[T: BaseModel](schema: type[T], items: object) -> list[T]:
    """Keep independently valid optional observations without inventing missing evidence."""
    if not isinstance(items, list):
        return []
    valid = []
    for item in items:
        try:
            valid.append(schema.model_validate(item))
        except ValidationError:
            continue
    return valid
