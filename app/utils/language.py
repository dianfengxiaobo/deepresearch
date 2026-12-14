from __future__ import annotations

import re
from typing import Literal


OutputLanguage = Literal["zh", "en"]
LanguageOption = Literal["auto", "zh", "en"]

_ZH_ALIASES = {"zh", "zh-cn", "zh_cn", "chinese", "中文", "汉语", "漢語"}
_EN_ALIASES = {"en", "en-us", "en_us", "english", "英文", "英语", "英語"}


def normalize_language_option(value: object) -> LanguageOption:
    normalized = str(value or "").strip().lower()
    if normalized in _ZH_ALIASES:
        return "zh"
    if normalized in _EN_ALIASES:
        return "en"
    return "auto"


def detect_output_language(query: str) -> OutputLanguage:
    """Detect the query's dominant writing language without changing the query.

    Latin words typically contain several letters per semantic unit, while a CJK
    character often carries a comparable amount of information by itself.  The
    weighted ratio prevents English product names from overwhelming a Chinese
    sentence, while an isolated Chinese entity does not flip an English sentence.
    """

    text = str(query or "")
    cjk_count = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", text))
    latin_count = len(re.findall(r"[A-Za-z]", text))
    if cjk_count == 0:
        return "en"
    if latin_count == 0:
        return "zh"
    cjk_share = cjk_count / (cjk_count + latin_count * 0.35)
    return "zh" if cjk_count >= 2 and cjk_share >= 0.4 else "en"


def resolve_output_language(query: str, language: object = "auto") -> OutputLanguage:
    normalized = normalize_language_option(language)
    if normalized in {"zh", "en"}:
        return normalized
    return detect_output_language(query)


def state_output_language(state: object) -> OutputLanguage:
    if isinstance(state, dict):
        saved = normalize_language_option(state.get("output_language"))
        if saved in {"zh", "en"}:
            return saved
    return "zh"
