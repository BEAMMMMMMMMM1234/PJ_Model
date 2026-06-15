from __future__ import annotations

from pathlib import Path
from typing import Any

from core.debug_writer import build_debug_paths, read_json_debug, write_json_debug
from utils.logger import get_logger


LOGGER = get_logger(__name__)


def _normalize_text_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _is_filled(value: Any) -> bool:
    text = _normalize_text_value(value)
    return bool(text) and text != "ไม่พบ"


def _field_names(document_type: str) -> list[str]:
    if document_type == "MedicationLabel":
        return [
            "medicine_name",
            "dose",
            "usage_instruction",
            "frequency",
            "meal_timing",
            "time_of_day",
            "warning",
            "storage_instruction",
        ]
    if document_type == "Appointment":
        return [
            "appointment_date",
            "appointment_time",
            "hospital_name",
            "doctor_name",
            "examination_room",
            "preparation_instruction",
            "other_lab_tests",
            "appointment_reason",
        ]
    return []


def _primary_stage(diagnosis: list[str]) -> str:
    if "YOLO_EMPTY" in diagnosis:
        return "YOLO"
    if "OCR_EMPTY" in diagnosis:
        return "OCR"
    if "CLASSIFICATION_FAILED" in diagnosis:
        return "CLASSIFICATION"
    if "EXTRACTION_FAILED" in diagnosis:
        return "EXTRACTION"
    return "OK"


def _next_action(primary_stage: str) -> str:
    actions = {
        "YOLO": "ตรวจ annotated image และปรับ YOLO threshold หรือ dataset",
        "OCR": "ตรวจ crop image และปรับ preprocessing / OCR parser",
        "CLASSIFICATION": "เพิ่ม keyword หรือ fuzzy matching",
        "EXTRACTION": "เพิ่ม regex/rule extraction จาก OCR evidence",
        "OK": "pipeline ทำงานครบ ตรวจคุณภาพผลลัพธ์กับ ground truth",
    }
    return actions.get(primary_stage, "pipeline ทำงานครบ ตรวจคุณภาพผลลัพธ์กับ ground truth")


def build_diagnostic_report(
    image_path: str,
    debug_root: Path | None = None,
    runtime_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    paths = build_debug_paths(image_path)
    if debug_root is not None:
        paths["report"] = debug_root / "report" / f"{Path(image_path).stem}_report.json"
    else:
        paths["report"] = Path("debug") / "report" / f"{Path(image_path).stem}_report.json"

    ocr_debug = read_json_debug(paths["ocr_evidence"]) or {}
    classification = read_json_debug(paths["classification"]) or {}
    extraction = read_json_debug(paths["extraction"]) or {}
    final_output = read_json_debug(paths["final_output"]) or {}
    runtime_summary = runtime_summary or {}

    image_name = Path(image_path).name
    box_count = len(ocr_debug.get("yolo_boxes", []) or []) or int(runtime_summary.get("box_count", 0) or 0)
    text_count = int(ocr_debug.get("text_count", 0) or 0) or int(runtime_summary.get("text_count", 0) or 0)
    sample_texts = list(ocr_debug.get("sample_texts", []) or [])[:10] or list(runtime_summary.get("sample_texts", []) or [])[:10]
    document_type = classification.get("document_type") or runtime_summary.get("document_type") or final_output.get("document_type") or "Unknown"
    extraction_structured_data = extraction.get("structured_data_before_validation") or runtime_summary.get("structured_data_before_validation") or {}
    structured_data = extraction_structured_data or final_output.get("structured_data", {}) or {}
    field_names = _field_names(document_type)
    filled_fields = [field for field in field_names if _is_filled(structured_data.get(field))]
    missing_fields = [field for field in field_names if field not in filled_fields]

    diagnosis: list[str] = []
    if box_count == 0:
        diagnosis.append("YOLO_EMPTY")
    if text_count == 0 or not sample_texts:
        diagnosis.append("OCR_EMPTY")
    if document_type == "Unknown":
        diagnosis.append("CLASSIFICATION_FAILED")
    if field_names and not filled_fields:
        diagnosis.append("EXTRACTION_FAILED")

    primary_stage = _primary_stage(diagnosis)

    report = {
        "image_name": image_name,
        "yolo": {
            "box_count": box_count,
        },
        "ocr": {
            "text_count": text_count,
            "sample_texts": sample_texts,
        },
        "classification": {
            "document_type": document_type,
            "medicine_score": int(classification.get("medicine_score", 0) or runtime_summary.get("medicine_score", 0) or 0),
            "appointment_score": int(classification.get("appointment_score", 0) or runtime_summary.get("appointment_score", 0) or 0),
        },
        "extraction": {
            "filled_fields": filled_fields,
            "missing_fields": missing_fields,
            "source": "debug/extraction" if extraction_structured_data else "final_output",
        },
        "diagnosis": diagnosis,
        "primary_stage": primary_stage,
        "next_action": _next_action(primary_stage),
    }

    try:
        write_json_debug(paths["report"], report, "diagnostic_report")
    except Exception as exc:
        LOGGER.warning("failed to write diagnostic report %s: %s", paths["report"], exc)
    return report
