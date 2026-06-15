from __future__ import annotations

from typing import Any

from utils.text_cleaner import clean_ocr_text, unique_preserve_order


def merge_ocr_outputs(full_image_result: dict[str, Any], yolo_region_result: dict[str, Any]) -> dict[str, Any]:
    full_boxes = list(full_image_result.get("boxes", []))
    region_boxes = list(yolo_region_result.get("boxes", []))
    all_boxes = full_boxes + region_boxes
    all_texts = unique_preserve_order(
        [entry.get("text", "") for entry in full_boxes]
        + [entry.get("text", "") for entry in region_boxes]
    )
    raw_text = clean_ocr_text("\n".join(all_texts))
    return {
        "raw_text": raw_text,
        "texts": all_texts,
        "boxes": all_boxes,
        "full_image_text_count": len(full_boxes),
        "yolo_region_text_count": len(region_boxes),
    }

