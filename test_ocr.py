from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path

import cv2
from paddleocr import PaddleOCR

from core.paddle_reader import _parse_ocr_entries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone OCR test for a single crop image.")
    parser.add_argument(
        "image",
        nargs="?",
        default="debug/crops/6_box_1.jpg",
        help="Path to the crop image to test. Default: debug/crops/6_box_1.jpg",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    image_path = Path(args.image)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")

    print("paddleocr_version:", metadata.version("paddleocr"))
    print("paddlepaddle_version:", metadata.version("paddlepaddle"))
    print("crop_path:", image_path)
    print("crop_shape:", list(image.shape))
    print("det_model_path:", str(Path.home() / ".paddlex" / "official_models" / "PP-OCRv5_server_det"))
    print("rec_model_path:", str(Path("th_PP-OCRv5_mobile_rec")))

    engine = PaddleOCR(
        text_recognition_model_dir="th_PP-OCRv5_mobile_rec",
        text_recognition_model_name="PP-OCRv5_server_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    raw_result = engine.ocr(image)
    entries, texts = _parse_ocr_entries(raw_result)

    print("raw_result_type:", type(raw_result))
    print("raw_result:", json.dumps(raw_result, ensure_ascii=False, default=str)[:5000])
    print("parsed_texts:", json.dumps(texts, ensure_ascii=False))
    print("parsed_boxes:", json.dumps(entries, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
