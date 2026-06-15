from __future__ import annotations

from copy import deepcopy


APPOINTMENT_SCHEMA = {
    "status": "success",
    "document_type": "Appointment",
    "structured_data": {
        "appointment_date": "ไม่พบ",
        "appointment_time": "ไม่พบ",
        "hospital_name": "ไม่พบ",
        "doctor_name": "ไม่พบ",
        "examination_room": "ไม่พบ",
        "preparation_instruction": "ไม่พบ",
        "other_lab_tests": "ไม่พบ",
        "appointment_reason": "ไม่พบ",
    },
    "error": None,
}


def build_appointment_response(structured_data: dict | None = None, error: str | None = None) -> dict:
    result = deepcopy(APPOINTMENT_SCHEMA)
    if structured_data:
        result["structured_data"].update(structured_data)
    result["error"] = error
    return result

