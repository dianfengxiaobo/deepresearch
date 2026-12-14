from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.utils.language import OutputLanguage


PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


@lru_cache(maxsize=64)
def load_prompt(name: str, language: OutputLanguage = "zh") -> str:
    if language not in {"zh", "en"}:
        raise ValueError(f"Unsupported prompt language: {language!r}")
    prompt_path = PROMPTS_DIR / name if language == "zh" else PROMPTS_DIR / "en" / name
    if not prompt_path.is_file():
        raise FileNotFoundError(
            f"Missing {language!r} prompt {name!r}: {prompt_path}"
        )
    return prompt_path.read_text(encoding="utf-8").strip()


def split_markdown_sections(markdown: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current = "_root"
    sections[current] = []
    for line in markdown.splitlines():
        match = re.match(r"^##\s+(.*)$", line.strip())
        if match:
            current = match.group(1).strip()
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    output: dict[str, str] = {}
    for key, value in sections.items():
        body = "\n".join(value).strip()
        if body:
            output[key] = body
    return output


def extract_list_items(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        stripped = re.sub(r"^[\-\*\+]\s+", "", stripped)
        stripped = re.sub(r"^\d+\.\s+", "", stripped)
        if stripped:
            items.append(stripped)
    return items


def _strip_inline_markdown(value: str) -> str:
    cleaned = value.strip().strip("#").strip()
    while len(cleaned) >= 4 and (
        (cleaned.startswith("**") and cleaned.endswith("**"))
        or (cleaned.startswith("__") and cleaned.endswith("__"))
    ):
        cleaned = cleaned[2:-2].strip()
    return cleaned.strip("*_").strip()


def split_title_goal(item: str, language: OutputLanguage = "zh") -> tuple[str, str]:
    normalized = str(item).strip()
    # Planner output uses a spaced separator. Never treat an unspaced typographic
    # dash as structural punctuation because it commonly appears in year ranges.
    for delimiter in (" - ", " \u2013 ", " \u2014 ", "：", ": "):
        if delimiter not in normalized:
            continue
        title, goal = normalized.split(delimiter, 1)
        clean_title = _strip_inline_markdown(title)
        clean_goal = _strip_inline_markdown(goal)
        if clean_title and clean_goal:
            return clean_title, clean_goal
    clean_title = _strip_inline_markdown(normalized)
    fallback_goal = f"说明{clean_title}。" if language == "zh" else f"Describe {clean_title}."
    return clean_title, fallback_goal


def unique_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        normalized = item.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        output.append(normalized)
    return output


def tokenize(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-zA-Z0-9]{3,}", text.lower())}


def select_relevant_evidence(
    *,
    section_title: str,
    section_goal: str,
    evidence_cards: list[dict[str, Any]],
    limit: int = 6,
) -> list[dict[str, Any]]:
    if len(evidence_cards) <= limit:
        return evidence_cards
    section_terms = tokenize(f"{section_title} {section_goal}")
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for index, card in enumerate(evidence_cards):
        corpus = tokenize(f"{card.get('title', '')} {card.get('snippet', '')}")
        score = len(section_terms.intersection(corpus))
        scored.append((score, -index, card))
    ranked = [card for _, _, card in sorted(scored, reverse=True)]
    selected = ranked[:limit]
    return selected if selected else evidence_cards[:limit]


def format_evidence_cards(cards: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for card in cards:
        locator = f" ({card['locator']})" if card.get("locator") else ""
        snippet = str(card.get("snippet", "")).strip()
        lines.append(
            f"- {card['source_id']}: {card['title']} [{card['source_type']}, confidence={card['confidence']:.2f}]{locator}\n"
            f"  Snippet: {snippet}"
        )
    return "\n".join(lines)

def compact_markdown_body(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.strip())
