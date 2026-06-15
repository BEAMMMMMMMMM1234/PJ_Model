from __future__ import annotations

from typing import Any

from utils.text_cleaner import clean_ocr_text, unique_preserve_order


def _freeze_value(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze_value(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    return value


def _normalize_source(source: Any) -> str:
    value = str(source or "").strip()
    if value == "full_image":
        return "full_image"
    if value:
        return "region"
    return "region"


def _normalize_record(entry: dict[str, Any], default_source: str) -> dict[str, Any]:
    text = str(entry.get("text", "") or "").strip()
    box = entry.get("box")
    source = _normalize_source(entry.get("source", default_source))
    record = {
        "text": text,
        "box": box,
        "source": source,
    }
    if "score" in entry and entry.get("score") is not None:
        record["score"] = entry.get("score")
    return record


def _record_key(record: dict[str, Any]) -> tuple[Any, Any]:
    return (record.get("text", ""), _freeze_value(record.get("box")))


def merge_ocr_outputs(full_image_result: dict[str, Any], yolo_region_result: dict[str, Any]) -> dict[str, Any]:
    full_records = [_normalize_record(entry, "full_image") for entry in list(full_image_result.get("boxes", []))]
    region_records = [_normalize_record(entry, "region") for entry in list(yolo_region_result.get("boxes", []))]

    merged_records: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any]] = set()
    for record in full_records + region_records:
        key = _record_key(record)
        if key in seen:
            continue
        seen.add(key)
        merged_records.append(record)

    all_texts = unique_preserve_order([record.get("text", "") for record in merged_records if record.get("text", "")])
    raw_text = clean_ocr_text("\n".join(all_texts))
    return {
        "raw_text": raw_text,
        "texts": all_texts,
        "boxes": merged_records,
        "full_image_text_count": sum(1 for record in merged_records if record.get("source") == "full_image"),
        "yolo_region_text_count": sum(1 for record in merged_records if record.get("source") == "region"),
    }
