from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ultralytics import YOLO

from utils.box_utils import Box, expand_box


@dataclass
class YoloConfig:
    model_path: str = "best.pt"
    conf_threshold: float = 0.25
    pad_x_ratio: float = 0.08
    pad_y_ratio: float = 0.12
    min_pad_px: int = 8


class YoloTextDetector:
    def __init__(self, config: YoloConfig | None = None) -> None:
        self.config = config or YoloConfig()
        self._model: YOLO | None = None

    def _get_model(self) -> YOLO:
        if self._model is None:
            self._model = YOLO(self.config.model_path)
        return self._model

    def detect(self, image: Any) -> list[dict]:
        try:
            results = self._get_model().predict(image, conf=self.config.conf_threshold, verbose=False)
        except Exception:
            return []

        boxes: list[dict] = []
        if not results:
            return boxes

        result = results[0]
        if getattr(result, "boxes", None) is None:
            return boxes

        image_height, image_width = image.shape[:2]
        for box in result.boxes:
            xyxy = getattr(box, "xyxy", None)
            conf = getattr(box, "conf", None)
            if xyxy is None:
                continue
            coords = xyxy[0].tolist() if hasattr(xyxy[0], "tolist") else list(xyxy[0])
            expanded = expand_box(
                coords,
                image_w=image_width,
                image_h=image_height,
                margin=15,
                pad_x_ratio=self.config.pad_x_ratio,
                pad_y_ratio=self.config.pad_y_ratio,
                min_pad_px=self.config.min_pad_px,
            )
            confidence = float(conf[0].item()) if conf is not None and len(conf) else 0.0
            boxes.append(
                Box(
                    x1=int(coords[0]),
                    y1=int(coords[1]),
                    x2=int(coords[2]),
                    y2=int(coords[3]),
                    confidence=confidence,
                ).as_dict()
            )
            boxes[-1]["expanded_box"] = expanded
        return boxes
