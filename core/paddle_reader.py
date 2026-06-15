from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from paddleocr import PaddleOCR

from core.image_preprocess import enhance_for_ocr, resize_for_ocr
from utils.logger import get_logger
from utils.box_utils import crop_box, scale_box
from utils.text_cleaner import clean_ocr_text, normalize_whitespace, unique_preserve_order


LOGGER = get_logger(__name__)
_OCR_ENGINE: PaddleOCR | None = None
_OCR_ENGINE_LOAD_TIME: float | None = None
_EASYOCR_READER: Any | None = None
_EASYOCR_LOAD_ERROR: str = ""


def is_ocr_fast_mode() -> bool:
    value = os.environ.get("OCR_FAST_MODE", "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def is_ocr_region_first_enabled() -> bool:
    value = os.environ.get("OCR_REGION_FIRST", "").strip().lower()
    if value:
        return value in {"1", "true", "yes", "on"}
    return is_ocr_fast_mode()


def _ocr_debug_enabled() -> bool:
    return not is_ocr_fast_mode()


def get_ocr_engine() -> PaddleOCR:
    global _OCR_ENGINE, _OCR_ENGINE_LOAD_TIME
    if _OCR_ENGINE is None:
        start = time.perf_counter()
        _OCR_ENGINE = PaddleOCR(
            text_recognition_model_dir="th_PP-OCRv5_mobile_rec",
            text_recognition_model_name="PP-OCRv5_server_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        _OCR_ENGINE_LOAD_TIME = time.perf_counter() - start
        LOGGER.info("model_load_time=%.2fs", _OCR_ENGINE_LOAD_TIME)
    return _OCR_ENGINE


def _get_easyocr_reader() -> Any | None:
    global _EASYOCR_READER, _EASYOCR_LOAD_ERROR
    if _EASYOCR_READER is not None:
        return _EASYOCR_READER
    if _EASYOCR_LOAD_ERROR:
        return None
    try:
        import easyocr  # type: ignore
    except Exception as exc:
        _EASYOCR_LOAD_ERROR = str(exc)
        return None
    try:
        start = time.perf_counter()
        _EASYOCR_READER = easyocr.Reader(["th", "en"], gpu=False)
        LOGGER.info("easyocr_load_time=%.2fs", time.perf_counter() - start)
        return _EASYOCR_READER
    except Exception as exc:
        _EASYOCR_LOAD_ERROR = str(exc)
        LOGGER.warning("easyocr unavailable: %s", exc)
        return None


def _box_points_to_xyxy(points: Any) -> list[int] | None:
    if points is None:
        return None
    try:
        if hasattr(points, "tolist"):
            points = points.tolist()
        if not points:
            return None
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
    except Exception:
        return None


def _extract_text_score(item: Any) -> tuple[str, float]:
    if hasattr(item, "to_dict"):
        try:
            item = item.to_dict()
        except Exception:
            pass
    elif hasattr(item, "json") and not isinstance(item, dict):
        try:
            maybe_json = item.json() if callable(item.json) else item.json
            if isinstance(maybe_json, str):
                item = json.loads(maybe_json)
            else:
                item = maybe_json
        except Exception:
            pass
    if isinstance(item, (list, tuple)):
        if len(item) >= 3 and isinstance(item[0], (list, tuple)) and isinstance(item[1], str):
            text = normalize_whitespace(str(item[1]))
            try:
                score = float(item[2]) if item[2] is not None else 0.0
            except Exception:
                score = 0.0
            return text, score
        if len(item) == 2 and isinstance(item[1], (list, tuple)):
            text = str(item[1][0]) if item[1] else ""
            score = float(item[1][1]) if len(item[1]) > 1 else 0.0
            return normalize_whitespace(text), score
        if len(item) == 2 and not isinstance(item[0], (list, tuple, dict)):
            return normalize_whitespace(str(item[0])), float(item[1]) if item[1] is not None else 0.0
        if len(item) >= 2 and isinstance(item[-1], (list, tuple)):
            text = str(item[-1][0]) if item[-1] else ""
            score = float(item[-1][1]) if len(item[-1]) > 1 else 0.0
            return normalize_whitespace(text), score
    if isinstance(item, dict):
        for key in ("rec_text", "text", "ocr_text", "transcription"):
            if key in item and item[key] is not None:
                text = normalize_whitespace(str(item[key]))
                break
        else:
            text = ""
        for key in ("rec_score", "score", "confidence", "prob"):
            if key in item and item[key] is not None:
                try:
                    return text, float(item[key])
                except Exception:
                    pass
        return text, 0.0
    return normalize_whitespace(str(item)), 0.0


def _extract_box(item: Any) -> list[int] | None:
    if hasattr(item, "to_dict"):
        try:
            item = item.to_dict()
        except Exception:
            pass
    elif hasattr(item, "json") and not isinstance(item, dict):
        try:
            maybe_json = item.json() if callable(item.json) else item.json
            if isinstance(maybe_json, str):
                item = json.loads(maybe_json)
            else:
                item = maybe_json
        except Exception:
            pass
    if isinstance(item, dict):
        for key in ("box", "bbox", "points", "polygon", "dt_polys"):
            if key in item and item[key] is not None:
                value = item[key]
                if isinstance(value, list) and value and isinstance(value[0], (list, tuple)):
                    return _box_points_to_xyxy(value)
                if isinstance(value, (list, tuple)) and len(value) == 4:
                    return [int(v) for v in value]
        return None
    if isinstance(item, (list, tuple)) and item:
        first = item[0]
        if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple, float, int)):
            return _box_points_to_xyxy(first)
    return None


def _flatten_ocr_result(result: Any) -> list[Any]:
    if result is None:
        return []
    if isinstance(result, (list, tuple)):
        if len(result) == 1 and isinstance(result[0], (list, tuple)) and result and result[0] and not isinstance(result[0][0], (str, bytes)):
            return list(result[0])
        return list(result)
    if hasattr(result, "__iter__") and not isinstance(result, (str, bytes, dict)):
        try:
            return list(result)
        except Exception:
            return [result]
    return [result]


def _image_summary(image: np.ndarray) -> str:
    try:
        shape = "x".join(str(v) for v in image.shape)
        return f"shape={shape} dtype={image.dtype} min={int(np.min(image))} max={int(np.max(image))}"
    except Exception:
        return "shape=unknown"


def _top_texts(entries: list[dict[str, Any]], limit: int = 5) -> list[str]:
    texts = [str(entry.get("text", "")).strip() for entry in entries if str(entry.get("text", "")).strip()]
    return unique_preserve_order(texts)[:limit]


def _max_score(entries: list[dict[str, Any]]) -> float:
    scores: list[float] = []
    for entry in entries:
        try:
            scores.append(float(entry.get("score", 0.0)))
        except Exception:
            continue
    return max(scores) if scores else 0.0


def _result_keys(raw_result: Any) -> list[str]:
    if isinstance(raw_result, dict):
        return list(raw_result.keys())
    return []


def _exception_message(error: Any) -> str:
    if error is None:
        return ""
    if isinstance(error, Exception):
        return str(error)
    return normalize_whitespace(str(error))


def _log_region_result(region_index: int, mode: str, raw_result: Any, texts: list[str], elapsed: float) -> None:
    LOGGER.info(
        "region[%d] mode=%s raw_type=%s keys=%s",
        region_index,
        mode,
        type(raw_result),
        _result_keys(raw_result),
    )
    LOGGER.info(
        "region[%d] mode=%s text_count=%d sample=%s",
        region_index,
        mode,
        len(texts),
        texts[:5],
    )
    LOGGER.info("region[%d] elapsed=%.2fs", region_index, elapsed)


def _parse_ocr_entries(raw_result: Any) -> tuple[list[dict[str, Any]], list[str]]:
    if isinstance(raw_result, Exception):
        return [], []
    if isinstance(raw_result, (list, tuple)) and raw_result and isinstance(raw_result[0], dict):
        first_item = raw_result[0]
        if any(key in first_item for key in ("rec_texts", "texts", "rec_text", "text", "ocr_text", "transcription")):
            return _parse_ocr_entries(first_item)
    if isinstance(raw_result, dict):
        text_items: list[Any] = []
        score_items: list[Any] | None = None
        for key in ("rec_texts", "texts"):
            value = raw_result.get(key)
            if isinstance(value, (list, tuple)):
                text_items = list(value)
                break
            if isinstance(value, str) and value.strip():
                text_items = [value]
                break
        for key in ("rec_scores", "scores", "confidences", "rec_confidences"):
            value = raw_result.get(key)
            if isinstance(value, (list, tuple)):
                score_items = list(value)
                break
        if text_items:
            entries: list[dict[str, Any]] = []
            for index, item in enumerate(text_items):
                text = ""
                score = 0.0
                if isinstance(item, (list, tuple)):
                    text, score = _extract_text_score(item)
                else:
                    text = normalize_whitespace(str(item))
                    if score_items is not None and index < len(score_items):
                        try:
                            score = float(score_items[index])
                        except Exception:
                            score = 0.0
                if not text:
                    continue
                entries.append(
                    {
                        "text": text,
                        "box": None,
                        "score": float(score),
                        "source": "yolo_region",
                    }
                )
            texts = unique_preserve_order(entry["text"] for entry in entries)
            return entries, texts
        scalar_text = ""
        scalar_score = 0.0
        for key in ("rec_text", "text", "ocr_text", "transcription"):
            value = raw_result.get(key)
            if value is not None:
                scalar_text = normalize_whitespace(str(value))
                break
        for key in ("rec_score", "score", "confidence", "prob"):
            value = raw_result.get(key)
            if value is not None:
                try:
                    scalar_score = float(value)
                except Exception:
                    scalar_score = 0.0
                break
        if scalar_text:
            entry = {
                "text": scalar_text,
                "box": None,
                "score": float(scalar_score),
                "source": "yolo_region",
            }
            return [entry], [scalar_text]
    entries: list[dict[str, Any]] = []
    for item in _flatten_ocr_result(raw_result):
        text, score = _extract_text_score(item)
        if not text:
            continue
        box = _extract_box(item)
        entries.append(
            {
                "text": text,
                "box": box,
                "score": float(score),
                "source": "yolo_region",
            }
        )
    texts = unique_preserve_order(entry["text"] for entry in entries)
    return entries, texts


def _build_region_attempt(
    variant: str,
    text_count: int,
    box_count: int,
    sample: list[str],
    error: str = "",
) -> dict[str, Any]:
    attempt = {
        "variant": variant,
        "text_count": int(text_count),
        "box_count": int(box_count),
        "sample": sample,
        "error": error,
    }
    return attempt


def run_rec_only_if_available(crop: np.ndarray) -> dict[str, Any]:
    """
    Try recognition-only OCR if the current PaddleOCR version exposes a compatible API.
    Never raise.
    Never return exception text as OCR text.
    """
    paddle_error = ""
    try:
        engine = get_ocr_engine()
        raw_result: Any = None
        try:
            raw_result = engine.ocr(crop, det=False, rec=True, cls=False)
        except TypeError as exc:
            paddle_error = str(exc)
        except Exception as exc:
            paddle_error = str(exc)

        if raw_result is not None:
            entries, texts = _parse_ocr_entries(raw_result)
            if texts:
                return {
                    "texts": texts,
                    "boxes": entries,
                    "error": "",
                }

        easyocr_reader = _get_easyocr_reader()
        if easyocr_reader is not None:
            try:
                easyocr_result = easyocr_reader.readtext(crop, detail=1, paragraph=False)
                entries, texts = _parse_ocr_entries(easyocr_result)
                if texts:
                    return {
                        "texts": texts,
                        "boxes": entries,
                        "error": "",
                    }
            except Exception as exc:
                LOGGER.warning("easyocr rec-only fallback failed: %s", exc)

        error_message = ""
        if raw_result is None:
            error_message = "rec-only not supported by current PaddleOCR API"
        elif paddle_error:
            error_message = "rec-only not supported by current PaddleOCR API"
        return {
            "texts": [],
            "boxes": [],
            "error": error_message,
        }
    except Exception as exc:
        return {
            "texts": [],
            "boxes": [],
            "error": str(exc) or "rec-only not supported by current PaddleOCR API",
        }


def _ocr_debug_stem() -> str:
    debug_path = os.environ.get("OCR_DEBUG_IMAGE_PATH", "").strip()
    if debug_path:
        return Path(debug_path).stem or "output"
    debug_stem = os.environ.get("OCR_DEBUG_IMAGE_STEM", "").strip()
    if debug_stem:
        return debug_stem
    return "output"


def _ocr_raw_debug_path(suffix: str) -> Path:
    return Path("debug") / "ocr_raw" / f"{_ocr_debug_stem()}_{suffix}.txt"


def _raw_debug_suffix(source: str, variant: str) -> str:
    if source == "full_image" and variant == "processed":
        return "full_processed"
    return f"{source}_{variant}"


def _write_raw_result_debug(suffix: str, raw_result: Any) -> None:
    if not _ocr_debug_enabled():
        return
    path = _ocr_raw_debug_path(suffix)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"type={type(raw_result)}",
            f"repr={repr(raw_result)[:5000]}",
        ]
        if isinstance(raw_result, list):
            lines.append(f"len={len(raw_result)}")
            if raw_result and isinstance(raw_result[0], dict):
                lines.append(f"first_item_keys={list(raw_result[0].keys())}")
        elif isinstance(raw_result, dict):
            lines.append(f"keys={list(raw_result.keys())}")
            first_item = None
            for key in ("data", "results", "items", "boxes", "texts"):
                value = raw_result.get(key)
                if isinstance(value, list) and value:
                    first_item = value[0]
                    break
            if isinstance(first_item, dict):
                lines.append(f"first_item_keys={list(first_item.keys())}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception as exc:
        LOGGER.warning("failed to write raw OCR debug %s: %s", path, exc)


def normalize_crop_for_ocr(crop: np.ndarray, target_height: int = 128, max_width: int = 1600) -> np.ndarray:
    h, w = crop.shape[:2]
    if h <= 0 or w <= 0:
        return crop

    scale = target_height / float(h)
    new_w = int(round(w * scale))
    new_h = int(target_height)

    if new_w > max_width:
        scale = max_width / float(w)
        new_w = int(max_width)
        new_h = int(round(h * scale))

    new_w = max(1, new_w)
    new_h = max(1, new_h)
    if new_w == w and new_h == h:
        return crop
    return cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


class PaddleTextReader:
    def __init__(
        self,
        model_dir: str = "th_PP-OCRv5_mobile_rec",
        model_name: str = "PP-OCRv5_server_rec",
    ) -> None:
        self.model_dir = model_dir
        self.model_name = model_name
        self._ocr: PaddleOCR | None = None

    def _get_ocr(self) -> PaddleOCR:
        return get_ocr_engine()

    def read(self, image: np.ndarray, source: str, variant: str = "default") -> dict:
        LOGGER.info("OCR input source=%s variant=%s %s", source, variant, _image_summary(image))
        try:
            raw_result = self._get_ocr().ocr(image, text_det_limit_side_len=1600)
        except Exception:
            raw_result = []
        _write_raw_result_debug(_raw_debug_suffix(source, variant), raw_result)

        entries, texts = _parse_ocr_entries(raw_result)
        for entry in entries:
            entry["source"] = source
        raw_text = clean_ocr_text("\n".join(texts))
        LOGGER.info(
            "parsed_ocr_entries source=%s variant=%s parsed_text_count=%d parsed_texts=%s",
            source,
            variant,
            len(texts),
            texts[:5],
        )
        LOGGER.info(
            "OCR output source=%s variant=%s text_count=%d box_count=%d sample=%s",
            source,
            variant,
            len(texts),
            len(entries),
            _top_texts(entries),
        )
        return {
            "raw_text": raw_text,
            "texts": texts,
            "boxes": entries,
            "source": source,
            "variant": variant,
        }

    def read_with_fallbacks(
        self,
        image_candidates: Iterable[tuple[str, np.ndarray]],
        source: str,
        success_threshold: int = 3,
    ) -> dict:
        attempts: list[dict[str, Any]] = []
        for variant, image in image_candidates:
            result = self.read(image, source=source, variant=variant)
            attempts.append(result)
            if len(result["texts"]) >= success_threshold:
                break

        if not attempts:
            return {"raw_text": "", "texts": [], "boxes": [], "source": source, "variant": "none"}

        best = max(
            attempts,
            key=lambda item: (
                len(item.get("texts", [])),
                len(item.get("raw_text", "")),
                len(item.get("boxes", [])),
            ),
        )
        best["attempts"] = [
            {
                "variant": item.get("variant", ""),
                "text_count": len(item.get("texts", [])),
                "box_count": len(item.get("boxes", [])),
                "sample": _top_texts(item.get("boxes", []), limit=3),
            }
            for item in attempts
        ]
        LOGGER.info(
            "OCR best source=%s variant=%s text_count=%d box_count=%d attempts=%s",
            source,
            best.get("variant", "unknown"),
            len(best.get("texts", [])),
            len(best.get("boxes", [])),
            best["attempts"],
        )
        return best

    def read_full_image(self, original_image: np.ndarray, processed_image: np.ndarray | None = None) -> dict:
        start = time.perf_counter()
        if is_ocr_fast_mode():
            fast_image = processed_image if processed_image is not None else original_image
            fast_image = resize_for_ocr(fast_image, max_side=960)
            if processed_image is not None:
                result = self.read(fast_image, source="full_image", variant="processed")
            else:
                result = self.read(fast_image, source="full_image", variant="original")
            LOGGER.info("full_image_text_count=%d", len(result.get("texts", [])))
            LOGGER.info("primary_stage=%s", "OK" if len(result.get("texts", [])) else "OCR")
            LOGGER.info("full_image_ocr_time=%.2fs", time.perf_counter() - start)
            return result
        candidates: list[tuple[str, np.ndarray]] = []
        if processed_image is not None:
            candidates.append(("processed", processed_image))
        candidates.extend(
            [
                ("original", original_image),
                ("original_resized_2400", resize_for_ocr(original_image, max_side=2400)),
                ("original_resized_2400_enhanced", enhance_for_ocr(resize_for_ocr(original_image, max_side=2400))),
            ]
        )
        result = self.read_with_fallbacks(candidates, source="full_image")
        LOGGER.info("full_image_text_count=%d", len(result.get("texts", [])))
        LOGGER.info("primary_stage=%s", "OK" if len(result.get("texts", [])) else "OCR")
        LOGGER.info("full_image_ocr_time=%.2fs", time.perf_counter() - start)
        return result

    def read_regions(
        self,
        image: np.ndarray,
        boxes: Iterable[dict],
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        max_side: int = 1800,
    ) -> dict:
        start_total = time.perf_counter()
        box_list = list(boxes)
        collected: list[dict] = []
        attempts: list[dict[str, Any]] = []
        region_attempts_by_box: list[dict[str, Any]] = []
        fast_mode = is_ocr_fast_mode()
        stem = _ocr_debug_stem()

        for region_index, box in enumerate(box_list, start=1):
            base_box = box.get("expanded_box") or [box["x1"], box["y1"], box["x2"], box["y2"]]
            adjusted_box = scale_box(base_box, scale_x=scale_x, scale_y=scale_y)
            crop = crop_box(image, adjusted_box)
            region_error = ""
            try:
                crop_path = Path("debug") / "crops" / f"{stem}_box_{region_index}.jpg"
                LOGGER.info(
                    "OCR crop before resize shape=%dx%d",
                    int(crop.shape[0]) if hasattr(crop, "shape") else 0,
                    int(crop.shape[1]) if hasattr(crop, "shape") else 0,
                )
                crop_readable = bool(hasattr(crop, "shape") and getattr(crop, "size", 0) > 0)
                LOGGER.info("region[%d] crop_path=%s crop_readable=%s", region_index, crop_path, crop_readable)
                normalized_crop = normalize_crop_for_ocr(crop, target_height=128, max_width=1600)
                LOGGER.info(
                    "OCR crop after resize shape=%dx%d",
                    int(normalized_crop.shape[0]) if hasattr(normalized_crop, "shape") else 0,
                    int(normalized_crop.shape[1]) if hasattr(normalized_crop, "shape") else 0,
                )

                region_attempts: list[dict[str, Any]] = []
                best_result = {
                    "raw_text": "",
                    "texts": [],
                    "boxes": [],
                    "source": "yolo_region",
                    "variant": "none",
                }

                pipeline_start = time.perf_counter()
                pipeline_raw_result: Any = None
                try:
                    pipeline_raw_result = self._get_ocr().ocr(normalized_crop)
                except Exception as exc:
                    region_error = _exception_message(exc)
                    LOGGER.warning("region[%d] mode=pipeline_det_rec error=%s", region_index, region_error)
                if not fast_mode:
                    _write_raw_result_debug(f"region_{region_index}_pipeline_det_rec", pipeline_raw_result)
                pipeline_entries, pipeline_texts = _parse_ocr_entries(pipeline_raw_result)
                LOGGER.info(
                    "region[%d] parsed_text_count=%d parsed_texts=%s",
                    region_index,
                    len(pipeline_texts),
                    pipeline_texts[:5],
                )
                pipeline_elapsed = time.perf_counter() - pipeline_start
                _log_region_result(region_index, "pipeline_det_rec", pipeline_raw_result, pipeline_texts, pipeline_elapsed)
                region_attempts.append(
                    _build_region_attempt(
                        variant="pipeline_det_rec",
                        text_count=len(pipeline_texts),
                        box_count=len(pipeline_entries),
                        sample=_top_texts(pipeline_entries, limit=3),
                        error=region_error,
                    )
                )
                if pipeline_texts:
                    best_result = {
                        "raw_text": clean_ocr_text("\n".join(pipeline_texts)),
                        "texts": pipeline_texts,
                        "boxes": pipeline_entries,
                        "source": "yolo_region",
                        "variant": "pipeline_det_rec",
                        "ocr_confidence": _max_score(pipeline_entries),
                    }
                else:
                    rec_result = run_rec_only_if_available(normalized_crop)
                    rec_error = _exception_message(rec_result.get("error", ""))
                    if rec_error:
                        LOGGER.warning("region[%d] mode=rec_only_fallback error=%s", region_index, rec_error)
                    rec_entries = list(rec_result.get("boxes", []))
                    rec_texts = list(rec_result.get("texts", []))
                    region_attempts.append(
                        _build_region_attempt(
                            variant="rec_only_fallback",
                            text_count=len(rec_texts),
                            box_count=len(rec_entries),
                            sample=_top_texts(rec_entries, limit=3),
                            error=rec_error,
                        )
                    )
                    if rec_texts:
                        best_result = {
                            "raw_text": clean_ocr_text("\n".join(rec_texts)),
                            "texts": rec_texts,
                            "boxes": rec_entries,
                            "source": "yolo_region",
                            "variant": "rec_only_fallback",
                            "ocr_confidence": _max_score(rec_entries),
                        }
                    elif not fast_mode:
                        parser_start = time.perf_counter()
                        parser_raw_result: Any = None
                        parser_error = ""
                        try:
                            parser_raw_result = self._get_ocr().ocr(normalized_crop, cls=False)
                        except Exception as exc:
                            parser_error = _exception_message(exc)
                            LOGGER.warning("region[%d] mode=parser_fallback error=%s", region_index, parser_error)
                        parser_entries, parser_texts = _parse_ocr_entries(parser_raw_result)
                        LOGGER.info(
                            "region[%d] parsed_text_count=%d parsed_texts=%s",
                            region_index,
                            len(parser_texts),
                            parser_texts[:5],
                        )
                        parser_elapsed = time.perf_counter() - parser_start
                        _log_region_result(
                            region_index,
                            "parser_fallback",
                            parser_raw_result,
                            parser_texts,
                            parser_elapsed,
                        )
                        if not fast_mode:
                            _write_raw_result_debug(f"region_{region_index}_parser_fallback", parser_raw_result)
                        region_attempts.append(
                            _build_region_attempt(
                                variant="parser_fallback",
                                text_count=len(parser_texts),
                                box_count=len(parser_entries),
                                sample=_top_texts(parser_entries, limit=3),
                                error=parser_error,
                            )
                        )
                        if parser_texts:
                            best_result = {
                                "raw_text": clean_ocr_text("\n".join(parser_texts)),
                                "texts": parser_texts,
                                "boxes": parser_entries,
                                "source": "yolo_region",
                                "variant": "parser_fallback",
                                "ocr_confidence": _max_score(parser_entries),
                            }

                best_box = list(best_result.get("boxes", []))
                best_sample = _top_texts(best_box, limit=3)
                best_variant = best_result.get("variant", "none")
                best_text_count = len(best_result.get("texts", []))
                best_box_count = len(best_box)
                best_confidence = float(best_result.get("ocr_confidence", 0.0) or 0.0)
                best_raw_text = best_result.get("raw_text", "")

                attempts.append(
                    {
                        "box_index": region_index,
                        "box": adjusted_box,
                        "attempts": region_attempts,
                        "best_result": {
                            "variant": best_variant,
                            "text_count": best_text_count,
                            "box_count": best_box_count,
                            "sample": best_sample,
                            "error": region_error,
                            "ocr_confidence": best_confidence,
                            "raw_text": best_raw_text,
                        },
                        "text_count": best_text_count,
                        "box_count": best_box_count,
                        "ocr_text": best_raw_text,
                        "ocr_confidence": best_confidence,
                        "source_variant": best_variant,
                        "sample": best_sample,
                        "error": region_error,
                    }
                )
                region_attempts_by_box.append(
                    {
                        "box_index": region_index,
                        "box": adjusted_box,
                        "attempts": region_attempts,
                        "best_result": {
                            "variant": best_variant,
                            "text_count": best_text_count,
                            "box_count": best_box_count,
                            "sample": best_sample,
                            "error": region_error,
                            "ocr_confidence": best_confidence,
                            "raw_text": best_raw_text,
                        },
                    }
                )
                collected.extend(best_box)
            except Exception as exc:
                LOGGER.warning("region[%d] failed: %s", region_index, exc)
                continue

        texts = unique_preserve_order(entry["text"] for entry in collected)
        raw_text = clean_ocr_text("\n".join(texts))
        LOGGER.info(
            "OCR region summary box_count=%d text_count=%d sample=%s",
            len(box_list),
            len(texts),
            texts[:5],
        )
        LOGGER.info("region_return texts=%s", texts[:10])
        LOGGER.info("region_return boxes=%s", best_box if 'best_box' in locals() else [])
        LOGGER.info("region_return text_count=%d", len(texts))
        LOGGER.info("region_text_count=%d", len(texts))
        LOGGER.info("primary_stage=%s", "OK" if len(texts) else "OCR")
        LOGGER.info("region_ocr_time=%.2fs", time.perf_counter() - start_total)
        return {
            "raw_text": raw_text,
            "texts": texts,
            "boxes": collected,
            "attempts": attempts,
            "region_attempts_by_box": region_attempts_by_box,
            "source": "yolo_region",
        }
