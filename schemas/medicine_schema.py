from __future__ import annotations

from copy import deepcopy


MEDICINE_SCHEMA = {
    "status": "success",
    "document_type": "MedicationLabel",
    "structured_data": {
        "medicine_name": "ไม่พบ",
        "dose": "ไม่พบ",
        "usage_instruction": "ไม่พบ",
        "frequency": "ไม่พบ",
        "meal_timing": "ไม่พบ",
        "time_of_day": "ไม่พบ",
        "warning": "ไม่พบ",
        "storage_instruction": "ไม่พบ",
    },
    "error": None,
}


def build_medicine_response(structured_data: dict | None = None, error: str | None = None) -> dict:
    result = deepcopy(MEDICINE_SCHEMA)
    if structured_data:
        result["structured_data"].update(structured_data)
    result["error"] = error
    return result

