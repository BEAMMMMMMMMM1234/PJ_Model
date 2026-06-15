from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def load_image(image_path: str) -> np.ndarray:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError("ไม่พบไฟล์ภาพ")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("ไม่สามารถอ่านข้อความจากภาพได้")

    return image


def resize_for_ocr(image: np.ndarray, max_side: int = 3000) -> np.ndarray:
    height, width = image.shape[:2]
    max_current = max(height, width)
    if max_current <= max_side:
        return image

    scale = max_side / float(max_current)
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def enhance_for_ocr(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=8, templateWindowSize=7, searchWindowSize=21)
    blurred = cv2.GaussianBlur(denoised, (0, 0), 1.0)
    sharpened = cv2.addWeighted(denoised, 1.25, blurred, -0.25, 0)
    enhanced = cv2.equalizeHist(sharpened)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


def preprocess_for_ocr(image_path: str, max_side: int = 3000) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    original_image = load_image(image_path)
    original_height, original_width = original_image.shape[:2]
    resized_image = resize_for_ocr(original_image, max_side=max_side)
    processed_image = enhance_for_ocr(resized_image)
    processed_height, processed_width = processed_image.shape[:2]
    scale_x = processed_width / float(original_width)
    scale_y = processed_height / float(original_height)
    return original_image, processed_image, {
        "image_path": str(Path(image_path)),
        "original_width": int(original_width),
        "original_height": int(original_height),
        "processed_width": int(processed_width),
        "processed_height": int(processed_height),
        "scale_x": float(scale_x),
        "scale_y": float(scale_y),
        "resize_scale": float(min(scale_x, scale_y)),
    }
