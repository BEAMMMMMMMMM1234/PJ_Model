from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 0.0

    def as_dict(self) -> dict:
        return {
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
            "confidence": float(self.confidence),
        }

    def as_xyxy(self) -> list[int]:
        return [int(self.x1), int(self.y1), int(self.x2), int(self.y2)]


def clamp(value: float, low: int, high: int) -> int:
    return int(max(low, min(high, round(value))))


def expand_box(
    box: Sequence[float],
    image_w: int,
    image_h: int,
    margin: int = 15,
    pad_x_ratio: float = 0.08,
    pad_y_ratio: float = 0.12,
    min_pad_px: int = 8,
) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    pad_x = max(margin, min_pad_px, int(width * pad_x_ratio))
    pad_y = max(margin, min_pad_px, int(height * pad_y_ratio))
    return [
        clamp(x1 - pad_x, 0, image_w - 1),
        clamp(y1 - pad_y, 0, image_h - 1),
        clamp(x2 + pad_x, 0, image_w - 1),
        clamp(y2 + pad_y, 0, image_h - 1),
    ]


def scale_box(box: Sequence[float], scale_x: float, scale_y: float) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    return [
        int(round(x1 * scale_x)),
        int(round(y1 * scale_y)),
        int(round(x2 * scale_x)),
        int(round(y2 * scale_y)),
    ]


def crop_region(image, box: Sequence[int]):
    x1, y1, x2, y2 = [int(v) for v in box[:4]]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = max(x1 + 1, x2)
    y2 = max(y1 + 1, y2)
    return image[y1:y2, x1:x2]


def crop_box(image, box: Sequence[int]):
    return crop_region(image, box)


def dedupe_boxes(boxes: Iterable[dict]) -> list[dict]:
    seen: set[tuple[int, int, int, int, str]] = set()
    result: list[dict] = []
    for box in boxes:
        key = (
            int(box.get("x1", 0)),
            int(box.get("y1", 0)),
            int(box.get("x2", 0)),
            int(box.get("y2", 0)),
            str(box.get("text", "")).strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(box)
    return result
