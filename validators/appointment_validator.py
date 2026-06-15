from __future__ import annotations

import re

from utils.text_cleaner import clip_value, contains_any


DATE_RE = re.compile(r"^(?:\d{1,2}/\d{1,2}/\d{4}|\d{1,2}\s+(?:มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)\s+\d{4})$")
TIME_RE = re.compile(r"^\d{1,2}:\d{2}(?:-\d{1,2}:\d{2})?$")


def validate_appointment_fields(fields: dict, ocr_bundle: dict) -> dict:
    result = {
        "appointment_date": clip_value(fields.get("appointment_date", "")),
        "appointment_time": clip_value(fields.get("appointment_time", "")),
        "hospital_name": clip_value(fields.get("hospital_name", "")),
        "doctor_name": clip_value(fields.get("doctor_name", "")),
        "examination_room": clip_value(fields.get("examination_room", "")),
        "preparation_instruction": clip_value(fields.get("preparation_instruction", "")),
        "other_lab_tests": clip_value(fields.get("other_lab_tests", "")),
        "appointment_reason": clip_value(fields.get("appointment_reason", "")),
    }

    texts = ocr_bundle.get("texts", [])
    joined = "\n".join(texts)
    if result["appointment_date"] != "ไม่พบ" and not DATE_RE.match(result["appointment_date"]):
        result["appointment_date"] = "ไม่พบ"
    if result["appointment_time"] != "ไม่พบ" and not TIME_RE.match(result["appointment_time"]):
        result["appointment_time"] = "ไม่พบ"
    if result["hospital_name"] != "ไม่พบ" and "โรงพยาบาล" not in joined:
        result["hospital_name"] = "ไม่พบ"
    if result["doctor_name"] != "ไม่พบ" and not contains_any(joined, ["นพ.", "พญ.", "แพทย์"]):
        result["doctor_name"] = "ไม่พบ"
    if result["appointment_reason"] != "ไม่พบ" and not contains_any(joined, ["ติดตามอาการ", "พบแพทย์", "ตรวจ"]):
        result["appointment_reason"] = "ไม่พบ"
    return result

