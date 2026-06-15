from __future__ import annotations

import json
import os
from typing import Any

import ollama

from extractors.appointment_extractor import extract_appointment_fields
from prompts.appointment_prompt import build_appointment_prompt
from schemas.appointment_schema import build_appointment_response
from validators.appointment_validator import validate_appointment_fields
from utils.logger import get_logger


LOGGER = get_logger(__name__)


def _safe_gemma_postprocess(structured_data: dict, ocr_text: str, host: str, model: str) -> dict | None:
    system_prompt, user_prompt = build_appointment_prompt(structured_data, ocr_text)
    try:
        client = ollama.Client(host=host)
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format="json",
            options={"temperature": 0},
        )
        content = response["message"]["content"] if isinstance(response, dict) else response.message.content
        if isinstance(content, dict):
            return content
        return json.loads(content)
    except Exception as exc:
        LOGGER.info("Gemma fallback for appointment: %s", exc)
        return None


def run_appointment_pipeline(ocr_bundle: dict[str, Any], classification: dict[str, Any]) -> dict:
    extractor_result = extract_appointment_fields(ocr_bundle)
    LOGGER.info("extractor result=%s", extractor_result)
    validated = validate_appointment_fields(extractor_result, ocr_bundle)
    LOGGER.info("validator result=%s", validated)

    gemma_output = _safe_gemma_postprocess(
        validated,
        ocr_bundle.get("raw_text", ""),
        host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
        model=os.environ.get("OLLAMA_MODEL", "gemma3"),
    )
    final_structured = validated
    if isinstance(gemma_output, dict):
        candidate = gemma_output.get("structured_data", gemma_output)
        if isinstance(candidate, dict):
            final_structured = validate_appointment_fields(candidate, ocr_bundle)

    debug_context = classification.get("_debug_context")
    if isinstance(debug_context, dict):
        debug_context["document_type"] = classification.get("document_type", "Appointment")
        debug_context["extractor_result"] = extractor_result
        debug_context["structured_data_before_validation"] = {
            key: extractor_result.get(key)
            for key in (
                "appointment_date",
                "appointment_time",
                "hospital_name",
                "doctor_name",
                "examination_room",
                "preparation_instruction",
                "other_lab_tests",
                "appointment_reason",
            )
        }
        debug_context["evidence"] = extractor_result.get("evidence", {})
        debug_context["evidence_map"] = extractor_result.get("evidence_map", {})
        debug_context["unmapped_texts"] = extractor_result.get("unmapped_texts", [])
        debug_context["validated_structured_data"] = validated
        debug_context["gemma_output"] = gemma_output
        debug_context["final_structured_data"] = final_structured

    return build_appointment_response(final_structured, error=None)
