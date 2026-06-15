from __future__ import annotations

import re
from typing import Any

from schemas.appointment_schema import APPOINTMENT_SCHEMA
from utils.logger import get_logger
from utils.text_cleaner import clip_value, first_match_line, split_lines, unique_preserve_order


LOGGER = get_logger(__name__)


DATE_PATTERNS = [
    r"\b\d{1,2}/\d{1,2}/\d{4}\b",
    r"\b\d{1,2}\s+(?:มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)\s+\d{4}\b",
]
TIME_PATTERN = re.compile(r"\b\d{1,2}:\d{2}(?:-\d{1,2}:\d{2})?\b")
DOCTOR_KEYWORDS = ["นพ.", "พญ.", "นายแพทย์", "แพทย์หญิง", "Dr.", "Doctor"]
DOCTOR_BLACKLIST = [
    "ปฏิบัติตัว",
    "พบแพทย์",
    "หมายเหตุ",
    "เวลา",
    "นัด",
    "ติดตามอาการ",
    "เตรียมตัว",
    "ตรวจ",
    "เจาะเลือด",
]
PREPARATION_KEYWORDS = [
    "สิ่งที่ต้องปฏิบัติตัวก่อนพบแพทย์",
    "การเตรียมตัว",
    "เตรียมตัว",
    "งดน้ำ",
    "งดอาหาร",
]
APPOINTMENT_REASON_KEYWORDS = [
    "หมายเหตุ",
    "นัดติดตาม",
    "Follow up",
    "Diagnosis",
    "Case",
    "ติดตามอาการ",
]


def _find_first_regex(lines: list[str], patterns: list[str]) -> str:
    for pattern in patterns:
        regex = re.compile(pattern)
        for line in lines:
            match = regex.search(line)
            if match:
                return match.group(0)
    return ""


def _find_first_regex_line(lines: list[str], patterns: list[str]) -> tuple[str, str]:
    for pattern in patterns:
        regex = re.compile(pattern)
        for line in lines:
            match = regex.search(line)
            if match:
                return match.group(0), line
    return "", ""


def _find_first_keyword_line(lines: list[str], keywords: list[str]) -> tuple[str, str]:
    for line in lines:
        if any(keyword in line for keyword in keywords):
            return line, line
    return "", ""


def _line_has_any(line: str, keywords: list[str]) -> bool:
    return any(keyword in line for keyword in keywords)


def _extract_doctor_name(lines: list[str]) -> tuple[str, str]:
    for line in lines:
        if _line_has_any(line, DOCTOR_BLACKLIST):
            continue
        for keyword in DOCTOR_KEYWORDS:
            if keyword in line:
                candidate = line.strip()
                if candidate == keyword:
                    continue
                return candidate, line
    return "ไม่พบ", ""


def _extract_preparation_instruction(lines: list[str]) -> tuple[str, str]:
    for line in lines:
        if _line_has_any(line, PREPARATION_KEYWORDS):
            return line.strip(), line
    return "", ""


def _extract_appointment_reason(lines: list[str]) -> tuple[str, str]:
    for line in lines:
        if not _line_has_any(line, APPOINTMENT_REASON_KEYWORDS):
            continue
        reason = line.strip()
        reason = re.sub(r"^หมายเหตุ\s*[:：]?\s*", "", reason)
        reason = re.sub(r"^นัดติดตามอาการ\s*", "ติดตามอาการ ", reason)
        reason = re.sub(r"^นัดติดตาม\s*", "ติดตาม ", reason)
        reason = re.sub(r"^นัด\s*", "", reason)
        reason = re.sub(r"\s+", " ", reason).strip()
        if reason:
            return reason, line
    return "", ""


def _collect_unmapped_texts(lines: list[str], used_lines: set[str]) -> list[str]:
    return [line for line in unique_preserve_order(lines) if line not in used_lines]


def extract_appointment_fields(ocr_bundle: dict[str, Any]) -> dict:
    lines = split_lines(ocr_bundle.get("raw_text", "")) or unique_preserve_order(ocr_bundle.get("texts", []))
    raw_text = ocr_bundle.get("raw_text", "")
    used_lines: set[str] = set()

    appointment_date, appointment_date_source = _find_first_regex_line(lines, DATE_PATTERNS)
    if appointment_date_source:
        used_lines.add(appointment_date_source)

    appointment_time, appointment_time_source = _find_first_regex_line(lines, [TIME_PATTERN.pattern])
    if appointment_time_source:
        used_lines.add(appointment_time_source)

    hospital_name, hospital_source = _find_first_keyword_line(lines, ["โรงพยาบาล"])
    if hospital_source:
        used_lines.add(hospital_source)

    doctor_name, doctor_source = _extract_doctor_name(lines)
    if doctor_source:
        used_lines.add(doctor_source)

    examination_room, examination_source = _find_first_keyword_line(lines, ["ห้องตรวจ", "ห้อง"])
    if examination_source:
        used_lines.add(examination_source)

    preparation_instruction, preparation_source = _extract_preparation_instruction(lines)
    if preparation_source:
        used_lines.add(preparation_source)

    other_lab_tests, other_lab_source = _find_first_keyword_line(lines, ["เจาะเลือด", "ตรวจเลือด", "ตรวจปัสสาวะ", "x-ray", "X-ray"])
    if other_lab_source:
        used_lines.add(other_lab_source)

    appointment_reason, appointment_reason_source = _extract_appointment_reason(lines)
    if appointment_reason_source:
        used_lines.add(appointment_reason_source)

    evidence_texts = ocr_bundle.get("texts", [])
    evidence_boxes = ocr_bundle.get("boxes", [])
    evidence_map = {
        "appointment_date": {"value": appointment_date, "source_text": appointment_date_source},
        "appointment_time": {"value": appointment_time, "source_text": appointment_time_source},
        "hospital_name": {"value": hospital_name, "source_text": hospital_source},
        "doctor_name": {"value": doctor_name, "source_text": doctor_source},
        "examination_room": {"value": examination_room, "source_text": examination_source},
        "preparation_instruction": {"value": preparation_instruction, "source_text": preparation_source},
        "other_lab_tests": {"value": other_lab_tests, "source_text": other_lab_source},
        "appointment_reason": {"value": appointment_reason, "source_text": appointment_reason_source},
    }
    unmapped_texts = _collect_unmapped_texts(lines, used_lines)
    LOGGER.info(
        "appointment OCR evidence raw_len=%d text_count=%d box_count=%d sample=%s",
        len(raw_text),
        len(evidence_texts),
        len(evidence_boxes),
        evidence_texts[:5],
    )

    return {
        "appointment_date": clip_value(appointment_date),
        "appointment_time": clip_value(appointment_time),
        "hospital_name": clip_value(hospital_name),
        "doctor_name": clip_value(doctor_name),
        "examination_room": clip_value(examination_room),
        "preparation_instruction": clip_value(preparation_instruction),
        "other_lab_tests": clip_value(other_lab_tests),
        "appointment_reason": clip_value(appointment_reason),
        "evidence_map": evidence_map,
        "unmapped_texts": unmapped_texts,
        "evidence": {
            "raw_text": raw_text,
            "texts": evidence_texts,
            "boxes": evidence_boxes,
            "attempts": ocr_bundle.get("attempts", []),
            "source": ocr_bundle.get("source", ""),
            "variant": ocr_bundle.get("variant", ""),
        },
        "schema": APPOINTMENT_SCHEMA,
    }
