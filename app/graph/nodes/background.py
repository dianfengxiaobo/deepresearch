from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.utils.logging import build_node_log, truncate
from app.utils.language import state_output_language
from app.utils.text import extract_list_items, load_prompt, split_markdown_sections, tokenize

if TYPE_CHECKING:
    from app.graph.builder import GraphRuntime
    from app.graph.state import ReportState


def _verbose_print(runtime: "GraphRuntime", message: str) -> None:
    if runtime.config.verbose_console:
        print(message, flush=True)


def _fallback_background(query: str, language: str = "zh") -> str:
    keywords = sorted(tokenize(query))[:6]
    keyword_lines = "\n".join(f"- {item}" for item in keywords) if keywords else "- core concepts"
    background_note = (
        "在深入检索前澄清术语、范围边界、潜在歧义和评估标准。"
        if language == "zh"
        else "Clarify terminology, scope boundaries, likely ambiguities, and evaluation criteria before deep retrieval."
    )
    return (
        "## Normalized Query\n"
        f"{query.strip()}\n\n"
        "## Background Notes\n"
        f"{background_note}\n\n"
        "## Candidate Search Terms\n"
        f"{keyword_lines}"
    )


def run_background_researcher(state: "ReportState", runtime: "GraphRuntime") -> dict:
    started_at = datetime.now(timezone.utc)
    _verbose_print(runtime, "[START] background_researcher")
    language = state_output_language(state)
    system_prompt = load_prompt("background.txt", language=language)
    research_current_date = str(state.get("research_current_date", "")).strip()
    research_current_year = int(state.get("research_current_year", 0) or 0)
    if not research_current_date or research_current_year <= 0:
        research_now = datetime.now().astimezone()
        research_current_date = research_now.date().isoformat()
        research_current_year = research_now.year
    if language == "en":
        user_prompt = (
            f"User query:\n{state['user_query']}\n\n"
            f"Unified time reference for this research: {research_current_date} ({research_current_year}). "
            "Interpret relative time expressions such as 'currently,' 'latest,' and 'recent years' against this reference. "
            "If the latest publicly available year predates this reference, note the publication lag only in Background Notes; "
            "do not silently turn the user's current task into a historical-year task.\n\n"
            "Return concise domain background notes, a normalized query, and candidate search terms. The normalized query must preserve "
            "every explicit user requirement. It may only clarify, expand, and disambiguate; it must not delete, replace, or weaken the original task. "
            "Continue to use the existing English Markdown headings. Write all natural-language content in English."
        )
    else:
        user_prompt = (
            f"用户问题：\n{state['user_query']}\n\n"
            f"本次研究的统一时间基准：{research_current_date}（{research_current_year}年）。"
            "用户使用‘目前’、‘当前’、‘最新’、‘最近几年’等相对时间表达时，请以这个时间基准理解；"
            "如果公开资料的最新可得年份早于该时间，只在 Background Notes 中说明资料时滞，不要擅自把用户的当前任务改成旧年份任务。\n\n"
            "请返回简洁领域背景笔记、规范化查询和候选检索词。规范化查询必须完整保留用户明确要求，"
            "只能澄清、展开和消歧，不能删减、替换或弱化原任务。输出仍使用既有英文 Markdown 标题。"
        )
    status = "ok"
    extra: dict[str, str] | None = None
    try:
        output = runtime.llm_service.complete("background_researcher", system_prompt, user_prompt)
    except Exception as exc:
        if not runtime.config.offline_fallback:
            raise
        output = _fallback_background(state["user_query"], language)
        status = "fallback"
        extra = {"reason": str(exc)}

    sections = split_markdown_sections(output)
    normalized_query = sections.get("Normalized Query", state["user_query"]).strip()
    background_notes = sections.get("Background Notes", output).strip()
    keywords = extract_list_items(sections.get("Candidate Search Terms", ""))
    if not keywords:
        keywords = sorted(tokenize(normalized_query))[:6]

    run_logs = state["run_logs"] + [
        build_node_log(
            node_name="background_researcher",
            started_at=started_at,
            input_summary=truncate(state["user_query"]),
            output_summary=truncate(background_notes),
            status=status,
            extra=extra,
        )
    ]
    _verbose_print(
        runtime,
        f"[END] background_researcher normalized_query=\"{truncate(normalized_query, 100)}\" keywords={len(keywords)}",
    )
    return {
        "normalized_query": normalized_query,
        "background_notes": background_notes,
        "background_keywords": keywords,
        "run_logs": run_logs,
    }
