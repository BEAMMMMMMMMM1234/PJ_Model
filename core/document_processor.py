from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2

from core.document_classifier import classify_document
from core.debug_writer import build_debug_paths, write_image_debug, write_json_debug
from core.diagnostic_report import build_diagnostic_report
from core.image_preprocess import preprocess_for_ocr
from core.ocr_merger import merge_ocr_outputs
from core.paddle_reader import PaddleTextReader, is_ocr_region_first_enabled
from core.yolo_detector import YoloConfig, YoloTextDetector
from pipelines.appointment_pipeline import run_appointment_pipeline
from pipelines.medication_pipeline import run_medication_pipeline
from utils.box_utils import crop_box, scale_box
from utils.logger import get_logger


LOGGER = get_logger(__name__)


def _is_fast_mode() -> bool:
    value = os.environ.get("OCR_FAST_MODE", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _error_result(message: str) -> dict[str, Any]:
    return {
        "status": "error",
        "document_type": "Unknown",
        "structured_data": {},
        "error": message,
    }


def _shape_list(image: Any) -> list[int]:
    try:
        return [int(v) for v in image.shape]
    except Exception:
        return []


def _sample_texts(texts: list[str], limit: int = 10) -> list[str]:
    return texts[:limit]


def _box_to_coords(box: dict[str, Any] | None) -> list[int]:
    if not isinstance(box, dict):
        return [0, 0, 0, 0]
    coords = box.get("expanded_box") or [box.get("x1", 0), box.get("y1", 0), box.get("x2", 0), box.get("y2", 0)]
    return [int(v) for v in coords[:4]]


def _coords_dict(coords: list[int]) -> dict[str, int]:
    x1, y1, x2, y2 = coords[:4]
    return {"x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)}


def _build_ocr_debug_payload(
    image_path: str,
    original_image: Any,
    processed_image: Any,
    yolo_boxes: list[dict[str, Any]],
    full_ocr: dict[str, Any],
    region_ocr: dict[str, Any],
    merged_ocr: dict[str, Any],
) -> dict[str, Any]:
    return {
        "image_path": image_path,
        "original_shape": _shape_list(original_image),
        "processed_shape": _shape_list(processed_image),
        "yolo_boxes": yolo_boxes,
        "full_image_ocr": full_ocr,
        "yolo_region_ocr": region_ocr,
        "attempts": {
            "full_image": full_ocr.get("attempts", []),
            "yolo_region": region_ocr.get("attempts", []),
        },
        "variant": {
            "full_image": full_ocr.get("variant", ""),
            "yolo_region": region_ocr.get("variant", ""),
        },
        "raw_text": merged_ocr.get("raw_text", ""),
        "texts": merged_ocr.get("texts", []),
        "boxes": merged_ocr.get("boxes", []),
        "text_count": len(merged_ocr.get("texts", [])),
        "sample_texts": _sample_texts(list(merged_ocr.get("texts", []))),
    }


def _build_classification_debug_payload(classification: dict[str, Any]) -> dict[str, Any]:
    return {
        "document_type": classification.get("document_type", "Unknown"),
        "medicine_score": classification.get("medicine_score", 0),
        "appointment_score": classification.get("appointment_score", 0),
        "medicine_hits": classification.get("medicine_hits", []),
        "appointment_hits": classification.get("appointment_hits", []),
        "method": classification.get("method", ""),
    }


def _build_extraction_debug_payload(debug_context: dict[str, Any]) -> dict[str, Any]:
    return {
        "document_type": debug_context.get("document_type", "Unknown"),
        "structured_data_before_validation": debug_context.get("structured_data_before_validation", {}),
        "evidence": {
            "field_sources": debug_context.get("evidence_map", {}),
            "ocr_evidence": debug_context.get("evidence", {}),
        },
        "unmapped_texts": debug_context.get("unmapped_texts", []),
    }


def _build_empty_extraction_debug_payload(document_type: str, merged_ocr: dict[str, Any]) -> dict[str, Any]:
    return {
        "document_type": document_type,
        "structured_data_before_validation": {},
        "evidence": {
            "field_sources": {},
            "ocr_evidence": {
                "raw_text": merged_ocr.get("raw_text", ""),
                "texts": merged_ocr.get("texts", []),
                "boxes": merged_ocr.get("boxes", []),
                "attempts": [],
            },
        },
        "unmapped_texts": merged_ocr.get("texts", []),
    }


def _build_runtime_summary(
    yolo_boxes: list[dict[str, Any]] | None = None,
    merged_ocr: dict[str, Any] | None = None,
    classification: dict[str, Any] | None = None,
    extraction_debug: dict[str, Any] | None = None,
    final_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged_ocr = merged_ocr or {}
    classification = classification or {}
    extraction_debug = extraction_debug or {}
    final_result = final_result or {}
    structured_data_before_validation = extraction_debug.get("structured_data_before_validation") or {}
    return {
        "box_count": len(yolo_boxes or []),
        "text_count": len(merged_ocr.get("texts", []) or []),
        "sample_texts": list(merged_ocr.get("texts", []) or [])[:10],
        "medicine_score": int(classification.get("medicine_score", 0) or 0),
        "appointment_score": int(classification.get("appointment_score", 0) or 0),
        "document_type": classification.get("document_type")
        or final_result.get("document_type")
        or "Unknown",
        "structured_data_before_validation": structured_data_before_validation,
    }


def _write_visual_debug_outputs(
    image_path: str,
    original_image: Any,
    yolo_boxes: list[dict[str, Any]],
    region_ocr: dict[str, Any],
    scale_x: float,
    scale_y: float,
) -> None:
    paths = build_debug_paths(image_path)
    stem = Path(image_path).stem or "output"
    try:
        annotated = original_image.copy()
    except Exception:
        annotated = original_image

    crop_metadata: list[dict[str, Any]] = []
    attempts_by_box = {
        int(item.get("box_index", index + 1)): item
        for index, item in enumerate(region_ocr.get("region_attempts_by_box", []))
        if isinstance(item, dict)
    }
    for index, box in enumerate(yolo_boxes, start=1):
        processed_coords = _box_to_coords(box)
        original_coords = processed_coords
        expanded_box = box.get("expanded_box") or processed_coords
        try:
            original_coords = [int(v) for v in (expanded_box[:4] if isinstance(expanded_box, list) else processed_coords)]
            original_coords = scale_box(original_coords, scale_x=scale_x, scale_y=scale_y)
            crop = crop_box(original_image, original_coords)
        except Exception:
            crop = original_image
        crop_path = paths["crops_dir"] / f"{stem}_box_{index}.jpg"
        write_image_debug(crop_path, crop, f"crop[{index}]")

        attempt = attempts_by_box.get(index, {})
        crop_metadata.append(
            {
                "box_index": index,
                "coordinates": _coords_dict(original_coords),
                "processed_coordinates": _coords_dict(processed_coords),
                "confidence": float(box.get("confidence", 0.0)),
                "ocr_text": attempt.get("best_result", {}).get("raw_text", ""),
                "ocr_confidence": float(attempt.get("best_result", {}).get("ocr_confidence", 0.0) or 0.0),
                "source_variant": attempt.get("best_result", {}).get("variant", ""),
                "crop_path": str(crop_path),
            }
        )

        if annotated is not None:
            try:
                x1, y1, x2, y2 = original_coords
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = str(index)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7
                thickness = 2
                (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
                label_x = max(0, x1)
                label_y = max(text_h + 8, y1)
                cv2.rectangle(
                    annotated,
                    (label_x, max(0, label_y - text_h - 8)),
                    (label_x + text_w + 8, label_y + baseline),
                    (0, 255, 0),
                    -1,
                )
                cv2.putText(
                    annotated,
                    label,
                    (label_x + 4, label_y - 4),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness,
                    cv2.LINE_AA,
                )
            except Exception:
                pass

    if annotated is not None:
        write_image_debug(paths["annotated_image"], annotated, "annotated")

    write_json_debug(paths["crop_metadata"], crop_metadata, "crop_metadata")


def _write_debug_outputs(
    image_path: str,
    ocr_debug: dict[str, Any] | None,
    classification: dict[str, Any] | None,
    extraction_debug: dict[str, Any] | None,
    final_result: dict[str, Any],
) -> None:
    paths = build_debug_paths(image_path)
    if ocr_debug is not None:
        write_json_debug(paths["ocr_evidence"], ocr_debug, "ocr_evidence")
    if classification is not None:
        write_json_debug(paths["classification"], classification, "classification")
    if extraction_debug is not None:
        write_json_debug(paths["extraction"], extraction_debug, "extraction")
    write_json_debug(paths["final_output"], final_result, "final_output")


def process_document(image_path: str) -> dict[str, Any]:
    LOGGER.info("image_path=%s", image_path)
    debug_ocr_payload: dict[str, Any] | None = None
    debug_classification_payload: dict[str, Any] | None = None
    debug_extraction_payload: dict[str, Any] | None = None
    runtime_summary: dict[str, Any] = {}

    def finish(result: dict[str, Any]) -> dict[str, Any]:
        fast_mode = _is_fast_mode()
        if fast_mode:
            paths = build_debug_paths(image_path)
            write_json_debug(paths["final_output"], result, "final_output")
        else:
            _write_debug_outputs(
                image_path=image_path,
                ocr_debug=debug_ocr_payload,
                classification=debug_classification_payload,
                extraction_debug=debug_extraction_payload,
                final_result=result,
            )
        build_diagnostic_report(image_path, runtime_summary=runtime_summary)
        return result

    try:
        original_image, processed_image, image_meta = preprocess_for_ocr(image_path)
    except FileNotFoundError:
        return finish(_error_result("ไม่พบไฟล์ภาพ"))
    except Exception:
        return finish(_error_result("ไม่สามารถอ่านข้อความจากภาพได้"))

    LOGGER.info(
        "original image size=%dx%d",
        image_meta["original_width"],
        image_meta["original_height"],
    )
    LOGGER.info(
        "processed image size=%dx%d",
        image_meta["processed_width"],
        image_meta["processed_height"],
    )
    LOGGER.info(
        "resize scale=%.4f",
        image_meta["resize_scale"],
    )

    detector = YoloTextDetector(YoloConfig(model_path="best.pt"))
    yolo_boxes = detector.detect(processed_image)
    runtime_summary = _build_runtime_summary(yolo_boxes=yolo_boxes)
    LOGGER.info("yolo boxes count=%d", len(yolo_boxes))
    for index, box in enumerate(yolo_boxes[:10], start=1):
        box_width = int(box["x2"]) - int(box["x1"])
        box_height = int(box["y2"]) - int(box["y1"])
        LOGGER.info(
            "yolo box[%d] x1=%d y1=%d x2=%d y2=%d w=%d h=%d conf=%.3f expanded=%s",
            index,
            int(box["x1"]),
            int(box["y1"]),
            int(box["x2"]),
            int(box["y2"]),
            box_width,
            box_height,
            float(box.get("confidence", 0.0)),
            box.get("expanded_box"),
        )

    reader = PaddleTextReader(model_dir="th_PP-OCRv5_mobile_rec")
    total_ocr_start = time.perf_counter()
    region_first_enabled = _is_fast_mode() and is_ocr_region_first_enabled()
    skip_full_image_ocr = False
    LOGGER.info("region_first_enabled=%s", region_first_enabled)

    empty_full_ocr = {
        "raw_text": "",
        "texts": [],
        "boxes": [],
        "source": "full_image",
        "variant": "skipped",
        "attempts": [],
    }
    empty_region_ocr = {
        "raw_text": "",
        "texts": [],
        "boxes": [],
        "attempts": [],
        "region_attempts_by_box": [],
        "source": "yolo_region",
    }

    full_ocr: dict[str, Any] = empty_full_ocr
    region_ocr: dict[str, Any] = empty_region_ocr
    full_image_ocr_time = 0.0
    region_ocr_time = 0.0

    if region_first_enabled and yolo_boxes:
        region_ocr_start = time.perf_counter()
        region_ocr = reader.read_regions(
            original_image,
            yolo_boxes,
            scale_x=image_meta["original_width"] / float(image_meta["processed_width"]),
            scale_y=image_meta["original_height"] / float(image_meta["processed_height"]),
            max_side=1800,
        )
        region_ocr_time = time.perf_counter() - region_ocr_start
        LOGGER.info("OCR YOLO region text count=%d", len(region_ocr["texts"]))
        LOGGER.info("region_ocr_time=%.2fs", region_ocr_time)
        LOGGER.info("OCR YOLO region evidence sample=%s attempts=%s", region_ocr["texts"][:5], region_ocr.get("attempts", []))
        if region_ocr["texts"]:
            skip_full_image_ocr = True
            full_ocr = empty_full_ocr
            LOGGER.info("full_image_ocr_time=0.00s")
        else:
            full_image_ocr_start = time.perf_counter()
            full_ocr = reader.read_full_image(original_image, processed_image)
            full_image_ocr_time = time.perf_counter() - full_image_ocr_start
            LOGGER.info("OCR full image text count=%d", len(full_ocr["texts"]))
            LOGGER.info("full_image_ocr_time=%.2fs", full_image_ocr_time)
            LOGGER.info(
                "OCR full image evidence variant=%s sample=%s attempts=%s",
                full_ocr.get("variant", "unknown"),
                full_ocr.get("texts", [])[:5],
                full_ocr.get("attempts", []),
            )
            if not full_ocr["texts"]:
                LOGGER.warning("full image OCR returned 0 texts; continuing with YOLO regions")
    else:
        if _is_fast_mode():
            LOGGER.info("region_first_enabled=False")
        full_image_ocr_start = time.perf_counter()
        full_ocr = reader.read_full_image(original_image, processed_image)
        full_image_ocr_time = time.perf_counter() - full_image_ocr_start
        LOGGER.info("OCR full image text count=%d", len(full_ocr["texts"]))
        LOGGER.info("full_image_ocr_time=%.2fs", full_image_ocr_time)
        LOGGER.info(
            "OCR full image evidence variant=%s sample=%s attempts=%s",
            full_ocr.get("variant", "unknown"),
            full_ocr.get("texts", [])[:5],
            full_ocr.get("attempts", []),
        )
        if not full_ocr["texts"] and yolo_boxes:
            LOGGER.warning("full image OCR returned 0 texts; continuing with YOLO regions")
        if yolo_boxes:
            region_ocr_start = time.perf_counter()
            region_ocr = reader.read_regions(
                original_image,
                yolo_boxes,
                scale_x=image_meta["original_width"] / float(image_meta["processed_width"]),
                scale_y=image_meta["original_height"] / float(image_meta["processed_height"]),
                max_side=1800,
            )
            region_ocr_time = time.perf_counter() - region_ocr_start
        LOGGER.info("OCR YOLO region text count=%d", len(region_ocr["texts"]))
        LOGGER.info("region_ocr_time=%.2fs", region_ocr_time)
        LOGGER.info("OCR YOLO region evidence sample=%s attempts=%s", region_ocr["texts"][:5], region_ocr.get("attempts", []))

    LOGGER.info("skip_full_image_ocr=%s", skip_full_image_ocr)
    LOGGER.info("primary_stage=%s", "REGION" if region_ocr.get("texts") else ("FULL_IMAGE" if full_ocr.get("texts") else "OCR"))
    LOGGER.info(
        "pre_merge full_image_text_count=%d region_text_count=%d",
        len(full_ocr.get("texts", [])),
        len(region_ocr.get("texts", [])),
    )

    if not _is_fast_mode():
        _write_visual_debug_outputs(
            image_path=image_path,
            original_image=original_image,
            yolo_boxes=yolo_boxes,
            region_ocr=region_ocr,
            scale_x=image_meta["original_width"] / float(image_meta["processed_width"]),
            scale_y=image_meta["original_height"] / float(image_meta["processed_height"]),
        )

    merged_ocr = merge_ocr_outputs(full_ocr, region_ocr)
    LOGGER.info("post_merge merged_text_count=%d", len(merged_ocr.get("texts", [])))
    LOGGER.info("post_merge merged_texts=%s", merged_ocr.get("texts", [])[:10])
    runtime_summary = _build_runtime_summary(yolo_boxes=yolo_boxes, merged_ocr=merged_ocr)
    debug_ocr_payload = _build_ocr_debug_payload(
        image_path=image_path,
        original_image=original_image,
        processed_image=processed_image,
        yolo_boxes=yolo_boxes,
        full_ocr=full_ocr,
        region_ocr=region_ocr,
        merged_ocr=merged_ocr,
    )
    LOGGER.info("total merged text count=%d", len(merged_ocr["texts"]))
    LOGGER.info("merged raw_text=%s", merged_ocr["raw_text"])
    total_ocr_time = time.perf_counter() - total_ocr_start
    LOGGER.info("total_ocr_time=%.2fs", total_ocr_time)
    LOGGER.info("before_classify raw_text_length=%d", len(merged_ocr["raw_text"]))
    LOGGER.info("before_classify raw_text_preview=%s", merged_ocr["raw_text"][:500])
    classification = classify_document(merged_ocr["raw_text"], merged_ocr["texts"])
    runtime_summary = _build_runtime_summary(
        yolo_boxes=yolo_boxes,
        merged_ocr=merged_ocr,
        classification=classification,
        final_result={},
    )
    debug_classification_payload = _build_classification_debug_payload(classification)
    LOGGER.info("medicine_score=%d", classification["medicine_score"])
    LOGGER.info("appointment_score=%d", classification["appointment_score"])
    LOGGER.info("document_type=%s", classification["document_type"])

    if not merged_ocr["raw_text"].strip():
        debug_extraction_payload = _build_empty_extraction_debug_payload(classification["document_type"], merged_ocr)
        runtime_summary = _build_runtime_summary(
            yolo_boxes=yolo_boxes,
            merged_ocr=merged_ocr,
            classification=classification,
            extraction_debug=debug_extraction_payload,
        )
        return finish(_error_result("ไม่สามารถอ่านข้อความจากภาพได้"))

    debug_context: dict[str, Any] = {}
    classification["_debug_context"] = debug_context

    if classification["document_type"] == "MedicationLabel":
        result = run_medication_pipeline(merged_ocr, classification)
    elif classification["document_type"] == "Appointment":
        result = run_appointment_pipeline(merged_ocr, classification)
    else:
        debug_extraction_payload = _build_empty_extraction_debug_payload(classification["document_type"], merged_ocr)
        runtime_summary = _build_runtime_summary(
            yolo_boxes=yolo_boxes,
            merged_ocr=merged_ocr,
            classification=classification,
            extraction_debug=debug_extraction_payload,
        )
        return finish(_error_result("ไม่สามารถแยกประเภทเอกสารได้"))

    debug_extraction_payload = _build_extraction_debug_payload(debug_context)
    runtime_summary = _build_runtime_summary(
        yolo_boxes=yolo_boxes,
        merged_ocr=merged_ocr,
        classification=classification,
        extraction_debug=debug_extraction_payload,
        final_result=result,
    )

    LOGGER.info("final JSON=%s", json.dumps(result, ensure_ascii=False))
    return finish(result)
