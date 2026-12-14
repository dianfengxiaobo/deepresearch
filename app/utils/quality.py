from __future__ import annotations

import re

from app.utils.text import unique_preserve_order


CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
ASCII_WORD_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9+&/._-]*")
HEADING_PATTERN = re.compile(r"(?m)^\s{0,3}#{1,6}\s+(.+?)\s*$")
ASCII_SUFFIX_AFTER_COLON_PATTERN = re.compile(
    r"[\uff1a:]\s*([A-Za-z][A-Za-z0-9+&/._()-]*(?:\s+[A-Za-z][A-Za-z0-9+&/._()-]*)+)\s*$"
)


def _strip_heading_markup(title: str) -> str:
    cleaned = re.sub(r"^\s*#{1,6}\s+", "", str(title or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.strip("*_` ")


def _has_cjk(text: str) -> bool:
    return bool(CJK_PATTERN.search(text))


def _cjk_count(text: str) -> int:
    return len(CJK_PATTERN.findall(text))


def _ascii_words(text: str) -> list[str]:
    return ASCII_WORD_PATTERN.findall(text)


def find_chinese_title_issues(
    title: str,
    *,
    context: str = "title",
    require_chinese: bool = True,
) -> list[str]:
    """Return generic title issues for a Chinese-language report contract."""
    cleaned = _strip_heading_markup(title)
    if not cleaned:
        return [f"{context} is empty"]

    issues: list[str] = []
    words = _ascii_words(cleaned)
    cjk_count = _cjk_count(cleaned)
    ascii_letter_count = len(re.findall(r"[A-Za-z]", cleaned))

    if require_chinese and not _has_cjk(cleaned) and (len(words) >= 2 or ascii_letter_count >= 8):
        issues.append(f"{context} is not written as a Chinese report title: {cleaned}")

    suffix_match = ASCII_SUFFIX_AFTER_COLON_PATTERN.search(cleaned)
    if suffix_match and _has_cjk(cleaned[: suffix_match.start()]):
        suffix = suffix_match.group(1).strip()
        if len(_ascii_words(suffix)) >= 2 and not _has_cjk(suffix):
            issues.append(f"{context} has an English task-like suffix after a colon: {cleaned}")

    if require_chinese and cjk_count > 0 and len(words) >= 3 and ascii_letter_count > max(12, cjk_count):
        issues.append(f"{context} is dominated by English wording in a Chinese report: {cleaned}")

    return unique_preserve_order(issues)


def find_markdown_heading_language_issues(
    markdown: str,
    *,
    context: str = "heading",
    require_chinese: bool = True,
) -> list[str]:
    issues: list[str] = []
    for match in HEADING_PATTERN.finditer(str(markdown or "")):
        heading = match.group(1).strip()
        issues.extend(find_chinese_title_issues(heading, context=context, require_chinese=require_chinese))
    return unique_preserve_order(issues)