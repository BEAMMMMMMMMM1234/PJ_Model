from __future__ import annotations

from typing import Iterable

from utils.text_cleaner import clean_ocr_text, split_lines


MEDICINE_KEYWORDS = {
    "รับประทาน": 3,
    "ครั้งละ": 3,
    "เม็ด": 2,
    "วันละ": 2,
    "ก่อนอาหาร": 3,
    "หลังอาหาร": 3,
    "เช้า": 1,
    "กลางวัน": 1,
    "เย็น": 1,
    "ก่อนนอน": 2,
    "ยา": 2,
    "เก็บ": 2,
    "คำเตือน": 3,
    "ห้าม": 2,
    "ระวัง": 2,
}

APPOINTMENT_KEYWORDS = {
    "นัด": 4,
    "ใบนัด": 5,
    "พบแพทย์": 4,
    "วันนัด": 4,
    "วันที่": 2,
    "เวลา": 2,
    "ห้องตรวจ": 3,
    "ห้อง": 1,
    "เจาะเลือด": 3,
    "งดน้ำ": 3,
    "งดอาหาร": 3,
    "โรงพยาบาล": 3,
    "แพทย์": 3,
    "นพ.": 3,
    "พญ.": 3,
    "ตรวจ": 2,
}


def _score_text(text: str, keywords: dict[str, int]) -> tuple[int, list[str]]:
    score = 0
    hits: list[str] = []
    for keyword, weight in keywords.items():
        if keyword in text:
            score += weight
            hits.append(keyword)
    return score, hits


def classify_document(raw_text: str, texts: Iterable[str] | None = None) -> dict:
    text_blob = clean_ocr_text(raw_text or "")
    text_lines = list(texts or split_lines(text_blob))
    text_blob = "\n".join(text_lines) if text_lines else text_blob
    medicine_score, medicine_hits = _score_text(text_blob, MEDICINE_KEYWORDS)
    appointment_score, appointment_hits = _score_text(text_blob, APPOINTMENT_KEYWORDS)

    if medicine_score == 0 and appointment_score == 0:
        document_type = "Unknown"
    elif abs(medicine_score - appointment_score) <= 2:
        document_type = "Unknown"
    elif medicine_score > appointment_score:
        document_type = "MedicationLabel"
    else:
        document_type = "Appointment"

    return {
        "method": "ocr_keyword_score",
        "document_type": document_type,
        "medicine_score": int(medicine_score),
        "appointment_score": int(appointment_score),
        "medicine_hits": medicine_hits,
        "appointment_hits": appointment_hits,
    }

