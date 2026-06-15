from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2

from utils.logger import get_logger


LOGGER = get_logger(__name__)


DEBUG_ROOT = Path("debug")


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return value.tolist()
        except Exception:
            pass
    return str(value)


def build_debug_paths(image_path: str) -> dict[str, Path]:
    stem = Path(image_path).stem or "output"
    return {
        "ocr_evidence": DEBUG_ROOT / "ocr_evidence" / f"{stem}.json",
        "classification": DEBUG_ROOT / "classification" / f"{stem}.json",
        "extraction": DEBUG_ROOT / "extraction" / f"{stem}.json",
        "final_output": DEBUG_ROOT / "final_output" / f"{stem}.json",
        "report": DEBUG_ROOT / "report" / f"{stem}_report.json",
        "annotated_image": DEBUG_ROOT / "annotated" / f"{stem}.jpg",
        "crops_dir": DEBUG_ROOT / "crops",
        "crop_metadata": DEBUG_ROOT / "crops" / f"{stem}_metadata.json",
    }


def write_json_debug(path: Path, payload: Any, label: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(_json_safe(payload), handle, ensure_ascii=False, indent=2)
    except Exception as exc:
        LOGGER.warning("failed to write %s debug file %s: %s", label, path, exc)


def write_image_debug(path: Path, image: Any, label: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(path), image)
        if not ok:
            raise ValueError("cv2.imwrite returned False")
    except Exception as exc:
        LOGGER.warning("failed to write %s image %s: %s", label, path, exc)


def read_json_debug(path: Path) -> Any | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None
