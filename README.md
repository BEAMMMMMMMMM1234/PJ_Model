# Thai OCR Document Processor

This project extracts structured data from Thai document images using:

- YOLO for text-region detection
- PaddleOCR for text recognition
- rule-based classification and post-processing
- optional `ollama` / Gemma post-processing for medication labels

## What is already included

- `best.pt` for the detector
- `th_PP-OCRv5_mobile_rec/` for the recognition model
- `test.PNG` as a symlink to `uploads/6.jpg` for quick local smoke tests

## Setup

1. Make sure you have Python 3.9+ installed.
2. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Run

Use the default sample image:

```bash
python main.py
```

Or pass a specific image path:

```bash
python main.py uploads/Appointment1.png
```

The script prints a JSON object with:

- `status`
- `document_type`
- `structured_data`
- `error` if something fails

## Notes

- `ollama` is optional. If it is not running locally, the pipeline falls back to the validated OCR output.
- The app sets OCR-related environment variables in `main.py` to reduce cache and threading issues on local machines.
- If you want to use a different sample image by default, update the `image` argument in `main.py`.

