from __future__ import annotations

import re
from typing import Iterable


WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def normalize_whitespace(text: str) -> str:
    text = text.replace("\u200b", " ")
    text = WHITESPACE_RE.sub(" ", text)
    text = MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def split_lines(text: str) -> list[str]:
    return [normalize_whitespace(line) for line in text.splitlines() if normalize_whitespace(line)]


def unique_preserve_order(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        normalized = normalize_whitespace(str(value))
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


def clean_ocr_text(text: str) -> str:
    return normalize_whitespace(text)


def contains_any(text: str, keywords: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(keyword.lower() in lowered for keyword in keywords)


def first_match_line(lines: list[str], keywords: Iterable[str]) -> str:
    for line in lines:
        if contains_any(line, keywords):
            return line
    return ""


def extract_regex_match(lines: list[str], pattern: str) -> str:
    regex = re.compile(pattern)
    for line in lines:
        match = regex.search(line)
        if match:
            return match.group(0)
    return ""


def clip_value(value: str, max_length: int = 120) -> str:
    value = normalize_whitespace(value)
    if not value:
        return "ไม่พบ"
    if len(value) > max_length:
        return "ไม่พบ"
    return value

