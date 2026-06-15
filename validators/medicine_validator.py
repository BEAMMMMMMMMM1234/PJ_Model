from __future__ import annotations

from utils.text_cleaner import clip_value, contains_any


def validate_medicine_fields(fields: dict, ocr_bundle: dict) -> dict:
    result = {
        "medicine_name": clip_value(fields.get("medicine_name", "")),
        "dose": clip_value(fields.get("dose", "")),
        "usage_instruction": clip_value(fields.get("usage_instruction", "")),
        "frequency": clip_value(fields.get("frequency", "")),
        "meal_timing": clip_value(fields.get("meal_timing", "")),
        "time_of_day": clip_value(fields.get("time_of_day", "")),
        "warning": clip_value(fields.get("warning", "")),
        "storage_instruction": clip_value(fields.get("storage_instruction", "")),
    }

    texts = ocr_bundle.get("texts", [])
    joined = "\n".join(texts)
    if result["time_of_day"] != "ไม่พบ" and result["time_of_day"] not in joined:
        result["time_of_day"] = "ไม่พบ"
    if result["meal_timing"] != "ไม่พบ" and result["meal_timing"] not in joined:
        result["meal_timing"] = "ไม่พบ"
    if result["usage_instruction"] != "ไม่พบ" and not contains_any(joined, ["รับประทาน", "ครั้งละ"]):
        result["usage_instruction"] = "ไม่พบ"
    return result

