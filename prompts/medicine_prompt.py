from __future__ import annotations

import json


def build_medicine_prompt(structured_data: dict, ocr_text: str) -> tuple[str, str]:
    system = (
        "You are a strict JSON post-processing engine for OCR. "
        "Return JSON only. Use only the provided structured_data and OCR_TEXT as evidence. "
        "Do not guess, do not invent, do not add new fields, do not change document_type. "
        "If a value is missing, keep 'ไม่พบ'. Keep values short."
    )
    user = json.dumps(
        {
            "document_type": "MedicationLabel",
            "structured_data": structured_data,
            "OCR_TEXT": ocr_text,
            "rules": [
                "Return JSON only.",
                "Use only structured_data as primary source.",
                "Use OCR_TEXT only as evidence.",
                "Do not add fields.",
                "Do not change document_type.",
                "Do not guess.",
                "If unsure, keep 'ไม่พบ'.",
            ],
        },
        ensure_ascii=False,
    )
    return system, user

