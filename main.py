from __future__ import annotations

import argparse
import json
import os
from typing import Any

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", "/private/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")

from core.document_processor import process_document as _process_document


def process_document(image_path: str) -> dict[str, Any]:
    return _process_document(image_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OCR pipeline for MedicationLabel and Appointment documents.")
    parser.add_argument("image", nargs="?", default="test.PNG", help="Path to the input image. Default: test.PNG")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = process_document(args.image)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
