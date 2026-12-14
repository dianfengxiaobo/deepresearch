from __future__ import annotations

import re


def make_source_id(index: int) -> str:
    return f"S{index}"


def slugify(value: str, max_length: int = 64) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower()).strip("-")
    if not cleaned:
        return "item"
    return cleaned[:max_length].rstrip("-")
