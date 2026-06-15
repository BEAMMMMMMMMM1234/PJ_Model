from __future__ import annotations

import re
from typing import Any

from schemas.medicine_schema import MEDICINE_SCHEMA
from utils.logger import get_logger
from utils.text_cleaner import clip_value, contains_any, split_lines, unique_preserve_order


LOGGER = get_logger(__name__)


DOSE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:MG|mg|มก\.?|ML|ml|มล\.?)\b")
FREQ_RE = re.compile(r"วันละ\s*\d+\s*ครั้ง")
TIME_OF_DAY_KEYWORDS = ["เช้า", "กลางวัน", "เย็น", "ก่อนนอน"]
MEAL_TIMING_KEYWORDS = ["ก่อนอาหาร", "หลังอาหาร", "พร้อมอาหาร"]
OCR_NORMALIZATION_REPLACEMENTS = [
    (r"วันบละ", "วันละ"),
    (r"ครัง้", "ครั้ง"),
    (r"ครัง(?!้)", "ครั้ง"),
    (r"เมด", "เม็ด"),
    (r"หลงอาหาร", "หลังอาหาร"),
]


def _normalize_ocr_text(text: str) -> str:
    normalized = text or ""
    for pattern, replacement in OCR_NORMALIZATION_REPLACEMENTS:
        normalized = re.sub(pattern, replacement, normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _normalize_lines(lines: list[str]) -> list[str]:
    return [_normalize_ocr_text(line) for line in lines]


def _find_medicine_name(lines: list[str]) -> str:
    blocked = ("รับประทาน", "ครั้งละ", "วันละ", "ก่อนอาหาร", "หลังอาหาร", "นัด", "โรงพยาบาล", "ห้อง", "เวลา")
    for line in lines:
        if len(line) < 2 or len(line) > 60:
            continue
        if contains_any(line, blocked):
            continue
        if re.search(r"\d", line):
            continue
        return clip_value(line)
    return "ไม่พบ"


def _find_first_regex_line(lines: list[str], pattern: re.Pattern[str]) -> tuple[str, str]:
    for line in lines:
        match = pattern.search(line)
        if match:
            return match.group(0), line
    return "", ""


def _find_first_keyword_line(lines: list[str], keywords: list[str]) -> tuple[str, str]:
    for line in lines:
        if any(keyword in line for keyword in keywords):
            return line, line
    return "", ""


def _find_first_keyword_value(lines: list[str], keywords: list[str]) -> tuple[str, str]:
    for line in lines:
        for keyword in keywords:
            if keyword in line:
                return keyword, line
    return "", ""


def _collect_keyword_values(lines: list[str], keywords: list[str]) -> tuple[str, list[str]]:
    found: list[str] = []
    source_line = ""
    for line in lines:
        for keyword in keywords:
            if keyword in line and keyword not in found:
                found.append(keyword)
                source_line = source_line or line
    return ", ".join(found), source_line


def _collect_unmapped_texts(lines: list[str], used_lines: set[str]) -> list[str]:
    return [line for line in unique_preserve_order(lines) if line not in used_lines]


def extract_medicine_fields(ocr_bundle: dict[str, Any]) -> dict:
    lines = split_lines(ocr_bundle.get("raw_text", "")) or unique_preserve_order(ocr_bundle.get("texts", []))
    normalized_lines = _normalize_lines(lines)
    raw_text = ocr_bundle.get("raw_text", "")
    used_lines: set[str] = set()

    dose, dose_source = _find_first_regex_line(normalized_lines, DOSE_RE)
    if dose_source:
        used_lines.add(dose_source)

    usage_instruction, usage_source = _find_first_keyword_line(normalized_lines, ["รับประทาน", "ครั้งละ"])
    if usage_source:
        used_lines.add(usage_source)

    frequency, frequency_source = _find_first_regex_line(normalized_lines, FREQ_RE)
    if frequency_source:
        used_lines.add(frequency_source)

    meal_timing, meal_source = _find_first_keyword_value(normalized_lines, MEAL_TIMING_KEYWORDS)
    if meal_source:
        used_lines.add(meal_source)

    time_of_day, time_of_day_source = _collect_keyword_values(normalized_lines, TIME_OF_DAY_KEYWORDS)
    if time_of_day_source:
        used_lines.add(time_of_day_source)

    warning, warning_source = _find_first_keyword_line(normalized_lines, ["ห้าม", "ระวัง", "คำเตือน", "อันตราย"])
    if warning_source:
        used_lines.add(warning_source)

    storage_instruction, storage_source = _find_first_keyword_line(normalized_lines, ["เก็บยา", "เก็บ", "อุณหภูมิ"])
    if storage_source:
        used_lines.add(storage_source)

    medicine_name = _find_medicine_name(normalized_lines)
    if medicine_name != "ไม่พบ":
        for line in normalized_lines:
            if line == medicine_name:
                used_lines.add(line)
                break

    evidence_texts = ocr_bundle.get("texts", [])
    evidence_boxes = ocr_bundle.get("boxes", [])
    evidence_map = {
        "medicine_name": {"value": medicine_name, "source_text": medicine_name if medicine_name != "ไม่พบ" else ""},
        "dose": {"value": dose, "source_text": dose_source},
        "usage_instruction": {"value": usage_instruction, "source_text": usage_source},
        "frequency": {"value": frequency, "source_text": frequency_source},
        "meal_timing": {"value": meal_timing, "source_text": meal_source},
        "time_of_day": {"value": time_of_day, "source_text": time_of_day_source},
        "warning": {"value": warning, "source_text": warning_source},
        "storage_instruction": {"value": storage_instruction, "source_text": storage_source},
    }
    unmapped_texts = _collect_unmapped_texts(lines, used_lines)
    LOGGER.info(
        "medicine OCR evidence raw_len=%d text_count=%d box_count=%d sample=%s",
        len(raw_text),
        len(evidence_texts),
        len(evidence_boxes),
        evidence_texts[:5],
    )

    return {
        "medicine_name": medicine_name,
        "dose": clip_value(dose),
        "usage_instruction": clip_value(usage_instruction),
        "frequency": clip_value(frequency),
        "meal_timing": clip_value(meal_timing),
        "time_of_day": clip_value(time_of_day),
        "warning": clip_value(warning),
        "storage_instruction": clip_value(storage_instruction),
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
        "schema": MEDICINE_SCHEMA,
    }
