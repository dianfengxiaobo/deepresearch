from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timezone
from typing import Any, TYPE_CHECKING

from app.models.evidence import EvidenceRegistry
from app.models.report import BlueprintSection, EvidenceMasterLedger, ReportBlueprint
from app.utils.incremental_artifacts import persist_incremental_state
from app.utils.language import state_output_language
from app.utils.logging import build_node_log, truncate
from app.utils.outline_retrieval_history import format_outline_query_history
from app.utils.text import (
    format_evidence_cards,
    load_prompt,
    split_markdown_sections,
    split_title_goal,
    tokenize,
    unique_preserve_order,
)

if TYPE_CHECKING:
    from app.graph.builder import GraphRuntime
    from app.graph.state import OutlineNode, ReportState, SectionContract


def _verbose_print(runtime: "GraphRuntime", message: str) -> None:
    if runtime.config.verbose_console:
        print(message, flush=True)


VALID_NODE_STATUSES = {"collecting", "write_ready", "drafted", "needs_deepen", "blocked", "locked"}
VALID_POSTWRITE_VERDICTS = {"pending", "pass", "fail", "invalid"}
VALID_RETRIEVAL_MODES = {"baseline", "targeted", "outline_global"}
VALID_POSTWRITE_FAILURE_TYPES = {"none", "writing", "evidence", "mixed", "unresolved", "unclear"}
VALID_RECOVERY_ACTIONS = {"none", "rewrite", "targeted_retrieval", "blocked"}
VALID_OUTLINE_REVIEW_VERDICTS = {"pending", "pass", "revise", "fail"}
VALID_OUTLINE_REFINEMENT_STATUSES = {"needs_retrieval", "needs_review", "ready", "blocked"}
VALID_OUTLINE_PLANNER_ACTIONS = {"search", "review", "finalize"}
VALID_EVIDENCE_SCOPES = {"local", "global"}
DEFAULT_MAX_NODE_REWRITES = 2
EXTRA_CRITICAL_QUALITY_REWRITES = 0
DEFAULT_MAX_NODE_NO_ADMISSION_ROUNDS = 1
DEFAULT_MAX_OUTLINE_REFINEMENT_ROUNDS = 5
ATOMIC_OUTLINE_CONTRACT = (
    "叶子执行契约：每个叶子节点只承担一个边界清楚、可单独检索和单独写作的研究任务；"
    "原子性主要约束 Question，不代表一个 Question 必须对应一个节点。一个节点可以包含若干共享主要对象、来源类型、检索路径和正文结构的原子 Question。"
    "每个 Question 只对应一个明确证据需求，并可由数量有限且范围明确的证据回答。"
    "发现复合或无边界问题时，先判断这些内容是否仍共享主要来源、检索路径和正文结构：共享时在原节点内重写或拆分 Question；若已经形成明显不同的来源类型、证据体系、检索路径、比较框架或独立正文结构，应拆成少量更聚焦的叶子节点。"
    "修订时同时允许合并过度重复的节点和拆分明显过载的节点；节点数量可以根据真实研究边界增加或减少，不要把 Analyst 的每条意见机械转换成新节点，也不要为了保持节点数量少而强行合并独立任务。"
)
DYNAMIC_OUTLINE_CONTRACT = (
    "动态大纲契约：始终从完整用户问题和完整大纲出发，根据新接纳证据持续核查结构。"
    "大纲应全面覆盖任务真正需要的维度，并在适合主题时组织定义、原因、机制、影响、问题、方案和有证据基础的洞察；"
    "不要机械套用所有分析维度。比较型任务应先建立能够回答核心问题的最小共同比较口径，不要构造所有对象、来源、类型和时间字段的完整矩阵；但用户明确指定的固定核心对象不能因为避免完整矩阵而被跳过。"
    "如果下游研究依赖有限、可枚举的核心对象集合，而且当前证据已足以在明确口径下形成稳定操作性集合，Planner 必须把具体对象真正写入当前完整大纲并说明必要局限；不能只保留‘以后确定对象’的计划。为保持既有两级格式，可在承担对象定义的执行节点任务描述中用一行紧凑文字列出对象，不新增第三层列表或自定义字段。少量非阻塞性边界不确定不应让全部下游研究继续等待。"
    "未公开、不适用、主体不同或不可直接比较可以作为限制性结论，但后续收敛时应有实际检索历史作为依据；尚未检索的用户核心缺口不能直接被当作资料限制。"
    "修订目标是让结构既收敛又保持合适粒度：重复、同源同任务的内容应合并或删除，明显混合了独立证据体系、检索路径或正文任务的过载节点应适度拆分。"
    "新增或拆分必须对应真实独立的研究边界，合并也必须确认任务和证据路径确实共享；节点数量不是单向增加或减少的目标。任何结构调整都不能让原始用户问题中明确要求回答的任务从大纲中消失；证据不足时应调整回答方式或说明限制，而不是删除任务。"
    "没有证据依据时不要为了显示动态更新而改动，也不要因每条新证据扩张大纲。"
)
DEFAULT_SCOPE_GUARDRAILS = (
    "Keep top-level sections distinct so each execution node has a single job.",
    "Do not let a node answer questions that belong to a sibling or parent section.",
    "Treat the global evidence registry as the master ledger and each node as a scoped subset consumer.",
)
DEFAULT_STYLE_CONSTRAINTS = (
    "State claims proportionally to the evidence available at the node level.",
    "Carry caveats and disagreement forward instead of smoothing them over.",
    "Prefer explicit scope boundaries over broad summary language inside execution nodes.",
)


_PLANNER_SECTION_ORDER = (
    "Report Title",
    "Research Goal",
    "Core Questions",
    "Recommended Outline",
    "Retrieval Priorities",
    "Next Action",
)
_PLANNER_HEADING_ALIASES = {
    "report title": "Report Title",
    "title of report": "Report Title",
    "报告标题": "Report Title",
    "标题": "Report Title",
    "research goal": "Research Goal",
    "research objective": "Research Goal",
    "research objectives": "Research Goal",
    "objective": "Research Goal",
    "研究目标": "Research Goal",
    "研究目的": "Research Goal",
    "core questions": "Core Questions",
    "key questions": "Core Questions",
    "research questions": "Core Questions",
    "核心问题": "Core Questions",
    "关键问题": "Core Questions",
    "研究问题": "Core Questions",
    "recommended outline": "Recommended Outline",
    "proposed outline": "Recommended Outline",
    "report outline": "Recommended Outline",
    "outline": "Recommended Outline",
    "推荐大纲": "Recommended Outline",
    "建议大纲": "Recommended Outline",
    "报告大纲": "Recommended Outline",
    "大纲": "Recommended Outline",
    "retrieval priorities": "Retrieval Priorities",
    "search priorities": "Retrieval Priorities",
    "retrieval plan": "Retrieval Priorities",
    "search plan": "Retrieval Priorities",
    "检索优先级": "Retrieval Priorities",
    "搜索优先级": "Retrieval Priorities",
    "检索重点": "Retrieval Priorities",
    "搜索重点": "Retrieval Priorities",
    "next action": "Next Action",
    "下一步动作": "Next Action",
    "下一步": "Next Action",
}
_PLANNER_ASCII_BULLET_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<marker>[-+*])\s+(?P<body>.+)$"
)
_PLANNER_UNICODE_BULLET_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<marker>[•·▪◦])\s*(?P<body>.+)$"
)
_PLANNER_DOTTED_NUMBER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<marker>\d+(?:\.\d+)+)(?:[.)、])?\s+(?P<body>.+)$"
)
_PLANNER_NUMBER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<marker>\d+)[.)、]\s*(?P<body>.+)$"
)
_PLANNER_PAREN_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)[（(](?P<marker>\d+|[A-Za-z]|[一二三四五六七八九十]+)[）)]\s*(?P<body>.+)$"
)
_PLANNER_LETTER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<marker>[A-Za-z])[.)、]\s*(?P<body>.+)$"
)
_PLANNER_CHINESE_NUMBER_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<marker>[一二三四五六七八九十]+)[、.)]\s*(?P<body>.+)$"
)


def _clean_planner_heading_label(value: str) -> str:
    cleaned = str(value).strip()
    cleaned = re.sub(r"^(?:\*\*|__)(?P<body>.*?)(?:\*\*|__)$", r"\g<body>", cleaned)
    cleaned = re.sub(r"^(?:\d+[.)、]|[（(][一二三四五六七八九十\d]+[）)])\s*", "", cleaned)
    cleaned = re.sub(r"[\s_-]+", " ", cleaned).strip().casefold()
    return cleaned


def _match_planner_heading(line: str) -> tuple[str, str] | None:
    """Recognize Planner-only section headings without relaxing shared Markdown parsing."""
    stripped = str(line).strip()
    if not stripped:
        return None
    stripped = re.sub(r"^#{1,4}\s*", "", stripped).strip()
    if stripped.startswith(("**", "__")) and stripped.endswith(("**", "__")):
        stripped = stripped[2:-2].strip()

    candidates: list[tuple[str, str]] = [(stripped, "")]
    for delimiter in ("：", ":"):
        if delimiter in stripped:
            label, inline_body = stripped.split(delimiter, 1)
            candidates.insert(0, (label.strip(), inline_body.strip()))

    for label, inline_body in candidates:
        canonical = _PLANNER_HEADING_ALIASES.get(_clean_planner_heading_label(label))
        if canonical:
            return canonical, inline_body
    return None


def _parse_planner_list_line(line: str) -> tuple[int, str, int | None, str] | None:
    """Return indent, body, explicit hierarchy depth, and marker kind."""
    for kind, pattern in (
        ("dotted_number", _PLANNER_DOTTED_NUMBER_RE),
        ("number", _PLANNER_NUMBER_RE),
        ("paren", _PLANNER_PAREN_MARKER_RE),
        ("letter", _PLANNER_LETTER_RE),
        ("chinese_number", _PLANNER_CHINESE_NUMBER_RE),
        ("bullet", _PLANNER_ASCII_BULLET_RE),
        ("bullet", _PLANNER_UNICODE_BULLET_RE),
    ):
        match = pattern.match(line)
        if not match:
            continue
        indent = len(match.group("indent").expandtabs(4))
        body = match.group("body").strip()
        if not body:
            return None
        explicit_depth: int | None = None
        if kind == "dotted_number":
            explicit_depth = min(match.group("marker").count("."), 2)
        return indent, body, explicit_depth, kind
    return None


def _looks_like_execution_question(value: str) -> bool:
    cleaned = str(value).strip().strip("*_ ")
    cleaned = re.sub(
        r"^(?:question|q|must\s+answer|问题|必须回答)\s*[:：\-]\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    if not cleaned:
        return False
    # Unprefixed text is only promoted to a question when punctuation makes the
    # intent explicit. This avoids treating titles such as "How AI Works" or
    # "Issues and Risks" as questions merely because of their first word.
    return cleaned.endswith(("?", "？"))


def _has_explicit_execution_question_marker(value: str) -> bool:
    cleaned = str(value).strip().strip("*_ ")
    if re.match(
        r"^(?:question|q|must\s+answer|问题|必须回答)\s*[:：\-]\s*.+$",
        cleaned,
        flags=re.IGNORECASE,
    ):
        return True
    letter_match = re.match(r"^[A-Za-z][.)、]\s*(?P<body>.+)$", cleaned)
    return bool(letter_match and _looks_like_execution_question(letter_match.group("body")))


def _canonicalize_execution_question(value: str) -> str:
    question = _parse_execution_question(value)
    if not question:
        question = str(value).strip().strip("*_ ")
        letter_match = re.match(r"^[A-Za-z][.)、]\s*(?P<body>.+)$", question)
        if letter_match and _looks_like_execution_question(letter_match.group("body")):
            question = letter_match.group("body").strip()
    return f"Question: {question}" if question else str(value).strip()


def _parse_execution_evidence_aliases(value: str) -> list[str] | None:
    cleaned = str(value).strip().strip("*_ ")
    match = re.match(
        r"^(?:evidence(?:\s+ids?)?|sources?|证据(?:\s*id)?|来源)\s*[:：-]\s*(?P<body>.*)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    body = match.group("body").strip()
    if not body or body.casefold() in {"none", "无", "暂无"}:
        return []
    return unique_preserve_order(
        alias.upper()
        for alias in re.findall(r"(?<![A-Za-z0-9_])(E\d+)(?![A-Za-z0-9_])", body, flags=re.IGNORECASE)
    )


def _canonicalize_execution_evidence(value: str) -> str:
    aliases = _parse_execution_evidence_aliases(value)
    if aliases is None:
        return str(value).strip()
    return f"Evidence: {', '.join(aliases) if aliases else 'None'}"


def _parse_planner_next_action(plan_text: str) -> str:
    sections = _split_planner_sections(plan_text)
    raw = sections.get("Next Action", "").strip().lower()
    raw = re.sub(r"^(?:[-+*]\s+|`+)|`+$", "", raw).strip()
    first = re.split(r"[\s，,。.;；]+", raw, maxsplit=1)[0] if raw else ""
    aliases = {
        "search": "search",
        "retrieve": "search",
        "retrieval": "search",
        "检索": "search",
        "搜索": "search",
        "review": "review",
        "critic": "review",
        "评审": "review",
        "审查": "review",
        "finalize": "finalize",
        "final": "finalize",
        "完成": "finalize",
        "定稿": "finalize",
    }
    return aliases.get(first, "")


def _canonicalize_outline_separator(value: str) -> str:
    """Normalize safe title-goal separator variants while avoiding year-range dashes."""
    item = str(value).strip()
    if any(delimiter in item for delimiter in (" - ", " – ", " — ", "：", ": ")):
        return item
    for pattern in (
        r"^(?P<title>.+?)\s*(?:->|→|⇒)\s*(?P<goal>.+)$",
        r"^(?P<title>.+?)\s*--+\s*(?P<goal>.+)$",
        r"^(?P<title>[^：]{1,100})：(?P<goal>.+)$",
        r"^(?P<title>[^:]{1,100}):(?P<goal>.+)$",
        r"^(?P<title>.+?)(?<!\d)[–—](?!\d)(?P<goal>.+)$",
    ):
        match = re.match(pattern, item)
        if not match:
            continue
        title = match.group("title").strip()
        goal = match.group("goal").strip()
        if title and goal and not title.lower().startswith(("http", "https")):
            return f"{title} - {goal}"
    return item


def _normalize_outline_body(lines: list[str]) -> tuple[list[str], list[str]]:
    parsed_lines = [_parse_planner_list_line(line) for line in lines]
    list_indents = [
        parsed[0]
        for parsed in parsed_lines
        if parsed is not None and parsed[2] is None and parsed[3] == "bullet"
    ]
    base_bullet_indent = min(list_indents) if list_indents else 0
    normalized: list[str] = []
    actions: list[str] = []
    have_section = False
    have_execution = False

    for raw_line, parsed in zip(lines, parsed_lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if parsed is None:
            if have_execution and _looks_like_execution_question(stripped):
                normalized.append(f"    - {_canonicalize_execution_question(stripped)}")
                actions.append("converted_unmarked_outline_question")
            else:
                normalized.append(raw_line.rstrip())
            continue

        indent, body, explicit_depth, marker_kind = parsed
        if explicit_depth is not None:
            depth = explicit_depth
        elif marker_kind == "bullet":
            relative_indent = max(0, indent - base_bullet_indent)
            depth = 0 if relative_indent == 0 else min(2, max(1, round(relative_indent / 2)))
        elif indent > 0:
            depth = min(2, max(1, round(indent / 2)))
        elif marker_kind == "letter" and have_section:
            depth = 2 if have_execution and _looks_like_execution_question(body) else 1
        else:
            depth = 0

        evidence_aliases = _parse_execution_evidence_aliases(body)
        is_evidence = evidence_aliases is not None
        evidence_scope = _parse_execution_evidence_scope(body)
        metadata_line = _parse_execution_metadata_line(body)
        is_search_goal = bool(_parse_execution_search_goal(body))
        is_question = _has_explicit_execution_question_marker(body) or (
            depth >= 2 and _looks_like_execution_question(body)
        )
        if is_evidence and have_execution:
            depth = 2
            body = _canonicalize_execution_evidence(body)
        elif evidence_scope and have_execution:
            depth = 2
            body = f"Evidence Scope: {evidence_scope}"
        elif metadata_line and have_execution:
            depth = 2
            label = {"boundary_notes": "Boundary Note", "anti_overlap": "Anti Overlap", "out_of_scope": "Out of Scope"}[metadata_line[0]]
            body = f"{label}: {metadata_line[1]}"
        elif is_search_goal and have_execution:
            depth = 2
            body = f"Search Goal: {_parse_execution_search_goal(body)}"
        elif is_question:
            depth = 2
            body = _canonicalize_execution_question(body)
        else:
            body = _canonicalize_outline_separator(body)
            if depth <= 0 or not have_section:
                depth = 0
                have_section = True
                have_execution = False
            else:
                depth = 1
                have_execution = True

        normalized.append(f"{'  ' * depth}- {body}")
        if marker_kind != "bullet" or indent != depth * 2:
            actions.append("normalized_outline_list_hierarchy")
        if is_question and not str(parsed[1]).lower().startswith(("question", "q:")):
            actions.append("normalized_outline_question")
    return normalized, unique_preserve_order(actions)


def _normalize_simple_list_body(
    lines: list[str],
    *,
    accept_unmarked_questions: bool = False,
) -> tuple[list[str], list[str]]:
    normalized: list[str] = []
    actions: list[str] = []
    for line in lines:
        parsed = _parse_planner_list_line(line)
        if parsed is None:
            stripped = line.strip()
            if accept_unmarked_questions and _looks_like_execution_question(stripped):
                normalized.append(f"- {stripped}")
                actions.append("converted_unmarked_question_list_item")
            else:
                normalized.append(line.rstrip())
            continue
        _, body, _, marker_kind = parsed
        normalized.append(f"- {body}")
        if marker_kind != "bullet" or not line.lstrip().startswith("- "):
            actions.append("normalized_list_marker")
    return normalized, unique_preserve_order(actions)


def _normalize_planner_output(plan_text: str) -> tuple[str, list[str]]:
    """Normalize recoverable Planner formatting before deciding whether LLM repair is needed."""
    cleaned_lines: list[str] = []
    actions: list[str] = []
    for line in str(plan_text).replace("\r\n", "\n").replace("\r", "\n").splitlines():
        if re.match(r"^\s*```(?:markdown|md|text)?\s*$", line, flags=re.IGNORECASE):
            actions.append("removed_code_fence")
            continue
        cleaned_lines.append(line.rstrip())

    sections: dict[str, list[str]] = {heading: [] for heading in _PLANNER_SECTION_ORDER}
    current_heading: str | None = None
    recognized_heading_count = 0
    preamble_lines: list[str] = []
    for line in cleaned_lines:
        heading_match = _match_planner_heading(line)
        if heading_match:
            current_heading, inline_body = heading_match
            recognized_heading_count += 1
            if inline_body:
                sections[current_heading].append(inline_body)
                actions.append("split_inline_heading_body")
            if line.strip() != f"## {current_heading}":
                actions.append("normalized_section_heading")
            continue
        if current_heading is not None:
            sections[current_heading].append(line)
        elif line.strip():
            preamble_lines.append(line.strip())

    if recognized_heading_count == 0:
        return "\n".join(cleaned_lines).strip(), unique_preserve_order(actions)
    if preamble_lines:
        actions.append("removed_planner_preamble")

    output_parts: list[str] = []
    for heading in _PLANNER_SECTION_ORDER:
        body_lines = sections[heading]
        if not any(line.strip() for line in body_lines):
            continue
        if heading == "Recommended Outline":
            body_lines, section_actions = _normalize_outline_body(body_lines)
            actions.extend(section_actions)
        elif heading == "Core Questions":
            body_lines, section_actions = _normalize_simple_list_body(
                body_lines,
                accept_unmarked_questions=True,
            )
            actions.extend(section_actions)
        elif heading == "Retrieval Priorities":
            body_lines, section_actions = _normalize_simple_list_body(body_lines)
            actions.extend(section_actions)
        elif heading in {"Report Title", "Next Action"}:
            first_content = next((line.strip() for line in body_lines if line.strip()), "")
            parsed_title = _parse_planner_list_line(first_content)
            body_lines = [parsed_title[1] if parsed_title else first_content]
            if len([line for line in sections[heading] if line.strip()]) > 1:
                actions.append(
                    "collapsed_report_title_to_one_line"
                    if heading == "Report Title"
                    else "collapsed_next_action_to_one_line"
                )
        body = "\n".join(line for line in body_lines if line.strip()).strip()
        if body:
            output_parts.append(f"## {heading}\n{body}")
    return "\n\n".join(output_parts).strip(), unique_preserve_order(actions)


def _split_planner_sections(plan_text: str) -> dict[str, str]:
    normalized, _ = _normalize_planner_output(plan_text)
    return split_markdown_sections(normalized)

def _extract_explicit_list_items(text: str) -> list[str]:
    """Parse Planner list variants, excluding prose and italic notes."""
    items: list[str] = []
    for line in text.splitlines():
        parsed = _parse_planner_list_line(line)
        if parsed is None:
            continue
        item = parsed[1]
        if item:
            items.append(item)
    return items


def _extract_indented_list_items(text: str) -> list[tuple[int, str]]:
    """Return normalized Planner list items while preserving indentation."""
    items: list[tuple[int, str]] = []
    for line in text.splitlines():
        parsed = _parse_planner_list_line(line)
        if parsed is None:
            continue
        indent, body, explicit_depth, _ = parsed
        if explicit_depth is not None:
            indent = explicit_depth * 2
        items.append((indent, body))
    return items


def _parse_execution_question(value: str) -> str:
    cleaned = re.sub(
        r"^(?:[-+*•·▪◦]\s+)+",
        "",
        str(value).strip(),
    )
    match = re.match(
        r"^(?:question|q|must\s+answer|问题|必须回答)\s*[:：-]\s*(?P<question>.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group("question").strip()
    letter_match = re.match(r"^[A-Za-z][.)、]\s*(?P<question>.+)$", cleaned)
    if letter_match and _looks_like_execution_question(letter_match.group("question")):
        return letter_match.group("question").strip()
    return cleaned if _looks_like_execution_question(cleaned) else ""


def _parse_execution_search_goal(value: str) -> str:
    cleaned = re.sub(r"^(?:[-+*•·▪◦]\s+)+", "", str(value).strip())
    match = re.match(
        r"^(?:search\s*goal|retrieval\s*goal|检索目标|搜索目标)\s*[:：-]\s*(?P<goal>.+)$",
        cleaned,
        flags=re.IGNORECASE,
    )
    return match.group("goal").strip() if match else ""

def _sanitize_evidence_scope(value: object) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in VALID_EVIDENCE_SCOPES else "local"


def _parse_execution_evidence_scope(value: str) -> str:
    cleaned = re.sub(r"^(?:[-+*•·▪◦]\s+)+", "", str(value).strip())
    match = re.match(
        r"^(?:evidence\s*scope|证据范围|证据作用域)\s*[:：-]\s*(?P<scope>local|global)\s*$",
        cleaned,
        flags=re.IGNORECASE,
    )
    return _sanitize_evidence_scope(match.group("scope")) if match else ""


def _parse_execution_metadata_line(value: str) -> tuple[str, str] | None:
    cleaned = re.sub(r"^(?:[-+*•·▪◦]\s+)+", "", str(value).strip())
    patterns = (
        ("boundary_notes", r"^(?:boundary\s*note|边界说明|章节边界)\s*[:：-]\s*(?P<value>.+)$"),
        ("anti_overlap", r"^(?:anti[-_ ]?overlap|避免重复|去重边界)\s*[:：-]\s*(?P<value>.+)$"),
        ("out_of_scope", r"^(?:out\s*of\s*scope|不在范围|范围外)\s*[:：-]\s*(?P<value>.+)$"),
    )
    for key, pattern in patterns:
        match = re.match(pattern, cleaned, flags=re.IGNORECASE)
        if match:
            return key, match.group("value").strip()
    return None


def _parse_outline_structure(
    plan_text: str,
    query: str,
    *,
    use_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Parse a two-level outline with questions nested under execution nodes."""
    sections = _split_planner_sections(plan_text)
    raw_items = _extract_indented_list_items(sections.get("Recommended Outline", ""))
    # ``use_fallback`` is retained only for call-site compatibility. Backend code
    # never invents research sections when Planner output is missing or invalid.
    del query, use_fallback
    if not raw_items:
        return []

    root_indent = min(indent for indent, _ in raw_items)
    parsed: list[dict[str, Any]] = []
    current_section: dict[str, Any] | None = None
    current_execution: dict[str, Any] | None = None
    current_execution_indent = root_indent

    for indent, body in raw_items:
        if indent == root_indent:
            current_section = {
                "item": _strip_outline_number(body),
                "execution_nodes": [],
            }
            parsed.append(current_section)
            current_execution = None
            current_execution_indent = root_indent
            continue
        if current_section is None:
            continue

        evidence_aliases = _parse_execution_evidence_aliases(body)
        if evidence_aliases is not None and current_execution is not None and indent > current_execution_indent:
            current_execution["evidence_aliases"] = list(evidence_aliases)
            continue

        evidence_scope = _parse_execution_evidence_scope(body)
        if evidence_scope and current_execution is not None and indent > current_execution_indent:
            current_execution["evidence_scope"] = evidence_scope
            continue

        metadata_line = _parse_execution_metadata_line(body)
        if metadata_line and current_execution is not None and indent > current_execution_indent:
            current_execution[metadata_line[0]].append(metadata_line[1])
            continue

        search_goal = _parse_execution_search_goal(body)
        if search_goal and current_execution is not None and indent > current_execution_indent:
            current_execution["search_goals"].append(search_goal)
            continue
        if search_goal and current_execution is None:
            continue
        if evidence_aliases is not None and current_execution is None:
            continue

        question = _parse_execution_question(body)
        if question and current_execution is not None and indent > current_execution_indent:
            current_execution["questions"].append(question)
            continue
        if question and current_execution is None:
            # A question without a parent execution node is structurally ambiguous.
            # Ignore it here; schema validation will ask Planner to repair the hierarchy.
            continue

        current_execution = {
            "item": _strip_outline_number(body),
            "questions": [],
            "search_goals": [],
            "evidence_aliases": None,
            "evidence_scope": "",
            "out_of_scope": [],
            "anti_overlap": [],
            "boundary_notes": [],
        }
        current_section["execution_nodes"].append(current_execution)
        current_execution_indent = indent

    return parsed


def _strip_outline_number(item: str) -> str:
    """Remove numbering repeated inside bold titles, for example ``**1. Intro**``."""
    return re.sub(
        r"^(?P<markup>\*\*|__)?(?:\d+(?:\.\d+)*[.)、]?|[A-Za-z][.)、]|"
        r"[（(](?:\d+|[A-Za-z]|[一二三四五六七八九十]+)[）)]|"
        r"[一二三四五六七八九十]+[、.)])\s*",
        lambda match: match.group("markup") or "",
        str(item).strip(),
    ).strip()


def _parse_core_questions(plan_text: str, query: str) -> list[str]:
    sections = _split_planner_sections(plan_text)
    questions = _extract_explicit_list_items(sections.get("Core Questions", ""))
    del query
    return questions


def _parse_outline_items(plan_text: str, query: str) -> list[str]:
    outline_items = [
        str(section.get("item", "")).strip()
        for section in _parse_outline_structure(plan_text, query)
        if str(section.get("item", "")).strip()
    ]
    del query
    return outline_items

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "\u4e00": 1,
    "\u4e8c": 2,
    "\u4e09": 3,
    "\u56db": 4,
    "\u4e94": 5,
    "\u516d": 6,
}

def _parse_small_number(value: str) -> int | None:
    value = value.strip().lower()
    if value.isdigit():
        return int(value)
    return _NUMBER_WORDS.get(value)


def _extract_requested_section_limit(*texts: str) -> int | None:
    merged = "\n".join(text for text in texts if text)
    patterns = (
        r"(?:no\s+more\s+than|at\s+most|up\s+to|maximum|max(?:imum)?\s+of)\s+"
        r"(?P<number>\d+|one|two|three|four|five|six)\s+(?:top[- ]level\s+)?(?:chapters?|sections?)",
        r"(?:\u6700\u591a|\u4e0d\u8d85\u8fc7|\u81f3\u591a|\u6700\u5927)\s*(?P<number>\d+|[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d])\s*(?:\u4e2a)?(?:\u5927\u7ae0\u8282|\u7ae0\u8282|\u5927\u7ae0|\u7ae0|\u90e8\u5206)",
    )
    for pattern in patterns:
        match = re.search(pattern, merged, flags=re.IGNORECASE)
        if match:
            parsed = _parse_small_number(match.group("number"))
            if parsed and parsed > 0:
                return parsed
    return None



def _parse_retrieval_priorities(plan_text: str, query: str) -> list[str]:
    sections = _split_planner_sections(plan_text)
    priority_section = sections.get("Retrieval Priorities", "")
    priorities = _extract_explicit_list_items(priority_section)
    if not priorities:
        table_priorities: list[str] = []
        for line in priority_section.splitlines():
            stripped = line.strip()
            if not (stripped.startswith("|") and stripped.endswith("|")):
                continue
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if len(cells) < 2:
                continue
            if all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
                continue
            header = " ".join(cells[:2]).lower()
            if "section" in header and ("priority" in header or "focus" in header):
                continue
            table_priorities.append(f"{cells[0]}: {' | '.join(cells[1:])}")
        priorities = unique_preserve_order(table_priorities)
    del query
    return priorities

def _planner_schema_errors(plan_text: str) -> list[str]:
    """Return only hard failures that cannot be recovered deterministically."""
    normalized, _ = _normalize_planner_output(plan_text)
    sections = split_markdown_sections(normalized)
    errors: list[str] = []
    if not sections.get("Research Goal", "").strip():
        errors.append("Research Goal is missing or empty.")
    if not _extract_explicit_list_items(sections.get("Core Questions", "")):
        errors.append("Core Questions are missing or empty.")
    planner_action = _parse_planner_next_action(normalized)
    if planner_action == "search" and not _extract_explicit_list_items(
        sections.get("Retrieval Priorities", "")
    ):
        errors.append("Retrieval Priorities are missing or empty when Next Action is search.")
    if planner_action not in VALID_OUTLINE_PLANNER_ACTIONS:
        errors.append("Next Action is missing or invalid; use search, review, or finalize.")
    outline_text = sections.get("Recommended Outline", "")
    raw_outline_items = _extract_indented_list_items(outline_text)
    if not raw_outline_items:
        errors.append("Recommended Outline has no recognizable list items.")
        return errors
    parsed_structure = _parse_outline_structure(normalized, "", use_fallback=False)
    if not parsed_structure:
        errors.append("Recommended Outline has no recognizable top-level sections.")
        return errors
    if all(_parse_execution_question(str(section.get("item", ""))) for section in parsed_structure):
        errors.append("Recommended Outline contains questions but no recognizable section hierarchy.")
    for section in parsed_structure:
        execution_nodes = [node for node in section.get("execution_nodes", []) if isinstance(node, dict)]
        if not execution_nodes:
            errors.append(f"Section '{section.get('item', '')}' has no execution nodes.")
            continue
        for node in execution_nodes:
            if not [question for question in node.get("questions", []) if str(question).strip()]:
                errors.append(f"Execution node '{node.get('item', '')}' has no questions.")
            if not [goal for goal in node.get("search_goals", []) if str(goal).strip()]:
                errors.append(f"Execution node '{node.get('item', '')}' has no Search Goal line.")
            if node.get("evidence_aliases") is None:
                errors.append(f"Execution node '{node.get('item', '')}' has no Evidence line.")
            if _sanitize_evidence_scope(node.get("evidence_scope")) != str(node.get("evidence_scope", "")).strip().lower():
                errors.append(f"Execution node '{node.get('item', '')}' has no valid Evidence Scope line (local/global).")
    return errors


def _planner_schema_warnings(plan_text: str) -> list[str]:
    """Describe recoverable omissions without triggering another model call."""
    normalized, _ = _normalize_planner_output(plan_text)
    sections = split_markdown_sections(normalized)
    warnings: list[str] = []
    if not sections.get("Report Title", "").strip():
        warnings.append("Report Title is missing; the query-derived title will be used.")
    parsed_structure = _parse_outline_structure(normalized, "", use_fallback=False)
    missing_separator_count = 0
    for section in parsed_structure:
        if not any(delimiter in str(section.get("item", "")) for delimiter in (" - ", " – ", " — ", "：", ": ")):
            missing_separator_count += 1
        for node in section.get("execution_nodes", []):
            if not any(delimiter in str(node.get("item", "")) for delimiter in (" - ", " – ", " — ", "：", ": ")):
                missing_separator_count += 1
    if missing_separator_count:
        warnings.append(
            f"{missing_separator_count} outline item(s) omit an explicit title-goal separator; default responsibilities will be generated."
        )
    return warnings


_PLANNER_SCHEMA_REPAIR_SYSTEM_PROMPT = (
    "你是 Planner 输出的纯格式修复器。你不负责研究规划，也不拥有修改研究语义的权限。"
    "只能修复 Markdown 标题、列表、缩进、字段标签、分隔符和其他解析格式。"
    "不得新增、删除、重排、合并、拆分、重命名、改写、续写或补全任何研究内容、章节、问题、检索目标、证据绑定或下一步决策。"
    "如果原输出缺少实际内容或在中途截断，必须保留该缺失状态，不得猜测。"
)
ATOMIC_OUTLINE_CONTRACT_EN = (
    "Leaf execution contract: every leaf owns one boundary-clear research task that can be retrieved and written independently. "
    "Atomicity primarily constrains Questions; one Question need not equal one node. A node may contain several atomic Questions sharing principal objects, source types, retrieval paths, and prose structure. "
    "Each Question expresses one clear evidence need answerable by finite, bounded Evidence. For a compound or unbounded issue, keep shared-source/shared-path content in the node and rewrite or split its Questions; split into a few focused leaves when source types, evidence systems, retrieval paths, comparison frames, or prose tasks are materially different. "
    "Revision may merge redundant nodes and split overloaded ones. Node count follows real research boundaries; do not mechanically turn each Analyst comment into a node or force independent tasks together merely to keep the outline small."
)
DYNAMIC_OUTLINE_CONTRACT_EN = (
    "Dynamic outline contract: always reason from the complete user query and complete outline, continuously checking structure against newly admitted Evidence. Cover dimensions genuinely required by the task and organize definitions, causes, mechanisms, impacts, problems, solutions, and evidence-grounded insight only when appropriate. "
    "For comparisons, establish the minimum common definition that answers the core question rather than an all-object, source, type, and period matrix; explicit fixed core objects may not be skipped. When downstream research depends on a finite enumerable core set and current Evidence supports a stable operational set, instantiate the actual objects and necessary limitations in one compact line within the responsible execution node, without a third level or custom field. "
    "Undisclosed, not applicable, entity-mismatched, or incomparable may support convergence only with actual retrieval history; an unsearched core gap is not a data limitation. Merge duplicate/shared-path work, split genuinely overloaded independent evidence systems or prose tasks, and let node count follow real boundaries. Never let an explicit original requirement disappear; change answer strength or state limits when Evidence is insufficient. Do not change structure without Evidence merely to appear dynamic, and do not expand the outline for every new item."
)

_PLANNER_SCHEMA_REPAIR_SYSTEM_PROMPT_EN = (
    "You are a pure format repairer for Planner output. You do not perform research planning and have no authority to change research semantics. "
    "You may repair only Markdown headings, lists, indentation, field labels, separators, and other parsing format. "
    "Do not add, delete, reorder, merge, split, rename, rewrite, continue, or complete any research content, section, question, search goal, evidence binding, or next-step decision. "
    "If the original output lacks substantive content or is truncated, preserve that missing state and do not guess."
)


def _build_planner_schema_repair_prompt(plan_text: str, errors: list[str], language: str = "zh") -> str:
    error_lines = "\n".join(f"- {error}" for error in errors)
    if language == "en":
        return (
            "Repair only the format of the Planner output below so the existing parser can read it. Do not re-plan, expand, continue, or complete any research content. "
            "Return only the complete repaired Markdown, without explanation. It must contain exactly these English headings: Report Title, Research Goal, Core Questions, Recommended Outline, Retrieval Priorities, and Next Action. "
            "The final report is English: the report title, all section and execution-node titles, responsibilities, questions, and retrieval priorities must be written in English. "
            "Report Title must be one line of formal English. Core Questions and Recommended Outline must use Markdown lists. When Next Action is search, Retrieval Priorities must be a non-empty Markdown list; when it is review or finalize, Retrieval Priorities may be empty or retain an original non-list statement, and no retrieval item may be invented merely to satisfy formatting. "
            "Under Recommended Outline, each top-level section must use '- English section title - English section responsibility' or '- English section title: English section responsibility'. "
            "Nest the execution nodes required for that responsibility as '  - English node title - one specific English task' or with a colon. Under every execution node, first preserve and normalize one Evidence Scope line as '    - Evidence Scope: local' or '    - Evidence Scope: global'; only repair an existing scope and never invent one. "
            "Then preserve one Search Goal line as '    - Search Goal: one specific English search goal', the necessary atomic English questions as '    - Question: ...?', and one evidence binding line as '    - Evidence: E1, E2', or '    - Evidence: None'. "
            "When the original uses wrapper labels such as '- Section 1:', '- Responsibility:', '- Execution node:', or '- Questions:', you may remove only those wrapper labels and indentation, while preserving the existing substantive text verbatim and placing it into the required parser shape. Folding an existing section title plus its existing Responsibility text onto one top-level list item, folding an existing Execution node label into the node item, and flattening an existing Questions wrapper are pure format repairs, not semantic merging. Preserve every existing Boundary Note, Anti Overlap, and Out of Scope line under the same execution node; do not delete, rewrite, or relocate their substantive text. "
            "Never add, delete, reorder, semantically merge, split, rename, or rewrite the semantics of any section, execution node, Question, Search Goal, Boundary Note, Anti Overlap, Out of Scope, Evidence ID, Research Goal, Core Question, Retrieval Priority, or Next Action. If substantive content is absent, truncated, or unknowable from the original, do not guess, continue, or fabricate it; repair only format that is determinable from the text and leave irreparable structural errors invalid. Next Action must be only search, review, or finalize. Add no explanation, table, or extra heading.\n\n"
            f"Validation errors:\n{error_lines}\n\nOutput to repair:\n{plan_text}"
        )
    return (
        "请只修复下面 planner 输出的格式，使其能够被既有解析器读取。不要重新规划、扩写、续写或补全研究内容。"
        "只返回修复后的完整 Markdown，不要解释。必须严格包含这些英文标题："
        "Report Title、Research Goal、Core Questions、Recommended Outline、Retrieval Priorities、Next Action。"
        "最终报告是中文：报告标题、所有章节标题、执行节点标题、职责、问题和检索优先级都必须用中文。"
        "Report Title 只能是一行中文标题；Core Questions 和 Recommended Outline 必须使用 Markdown 列表。"
        "当 Next Action 为 search 时，Retrieval Priorities 必须使用非空 Markdown 列表；当 Next Action 为 review 或 finalize 时，"
        "Retrieval Priorities 可以为空或保留原文中的非列表说明，不得为了满足格式而凭空新增检索事项。"
        "在 Recommended Outline 下，每个一级章节必须使用 '- 中文章节标题 - 中文章节职责' 或 '- 中文章节标题：中文章节职责'。"
        "每个章节下嵌套完成该章节职责所必需的执行节点，格式为 '  - 中文节点标题 - 一个具体中文任务' 或 '  - 中文节点标题：一个具体中文任务'。"
        "每个执行节点下先保留并规范一行 Evidence Scope，格式为 '    - Evidence Scope: local' 或 '    - Evidence Scope: global'；只能修复原文已有 scope 的格式，若原文没有该语义不得猜测补造。"
        "然后列出一行检索目标，格式为 '    - Search Goal: 一个具体中文检索目标'。"
        "然后列出完成该任务所必需的原子化中文问题，格式为 '    - Question: ...?'。"
        "最后列出一行证据绑定，格式为 '    - Evidence: E1, E2'；没有证据时写 '    - Evidence: None'。"
        "严禁新增、删除、重排、合并、拆分、重命名或改写任何章节、执行节点、Question、Search Goal、Evidence ID、"
        "Research Goal、Core Question、Retrieval Priority 或 Next Action 的语义内容。"
        "如果原输出缺失某段实际内容、在中途截断或无法仅凭现有文本确定缺失内容，不得猜测、续写或补造；"
        "这种情况下只修复能够从原文确定的纯格式问题，无法修复的结构错误应保持无法通过校验。"
        "Next Action 必须只写 search、review 或 finalize。不要添加解释、表格或额外标题。\n\n"
        f"校验错误：\n{error_lines}\n\n"
        f"待修正输出：\n{plan_text}"
    )


def _last_llm_finish_reason(runtime: "GraphRuntime") -> str:
    usage = getattr(runtime.llm_service, "last_call_usage", None)
    if not isinstance(usage, dict):
        return ""
    return str(usage.get("_finish_reason", usage.get("finish_reason", "")) or "").strip().lower()


def _ensure_planner_schema(
    runtime: "GraphRuntime",
    system_prompt: str,
    plan_text: str,
    language: str = "zh",
) -> tuple[str, list[str], list[str], str]:
    normalized, _ = _normalize_planner_output(plan_text)
    original_errors = _planner_schema_errors(normalized)
    if not original_errors:
        return normalized, [], [], ""
    try:
        repaired = runtime.llm_service.complete(
            "planner",
            _PLANNER_SCHEMA_REPAIR_SYSTEM_PROMPT_EN if language == "en" else _PLANNER_SCHEMA_REPAIR_SYSTEM_PROMPT,
            _build_planner_schema_repair_prompt(normalized, original_errors, language),
        )
    except Exception as exc:
        return normalized, original_errors, original_errors, str(exc)
    if _last_llm_finish_reason(runtime) == "length":
        return normalized, original_errors, original_errors, "planner_schema_repair_truncated_by_length"
    repaired, _ = _normalize_planner_output(repaired)
    remaining_errors = _planner_schema_errors(repaired)
    return repaired, original_errors, remaining_errors, ""


def _complete_planner_with_empty_retry(
    runtime: "GraphRuntime",
    system_prompt: str,
    user_prompt: str,
    language: str = "zh",
) -> tuple[str, bool, str]:
    """Generate a full Planner response, retrying once when the model returns empty text.

    An empty response has no structure that can be repaired safely.  Sending it to
    the schema-repair prompt lets the model invent a plan without the original task
    context, which can introduce topic drift.  Retry the original generation prompt
    instead and only let non-empty output enter the normalization/repair pipeline.
    """
    plan_text = runtime.llm_service.complete("planner", system_prompt, user_prompt)
    finish_reason = _last_llm_finish_reason(runtime)
    if finish_reason == "length":
        return str(plan_text), False, finish_reason
    if str(plan_text).strip():
        return str(plan_text), False, finish_reason

    empty_instruction = (
        "The previous response was empty. Regenerate the complete research plan and two-level executable outline from the user query above."
        if language == "en"
        else "上一次返回为空。请根据上述用户问题重新完整生成研究计划和两级可执行大纲。"
    )
    output_instruction = (
        "Return only the complete Planner Markdown schema, with no explanation or partial patch. Write all natural-language content in English."
        if language == "en"
        else "只返回完整 planner Markdown schema，不要解释，也不要返回局部补丁。"
    )
    atomic_contract = ATOMIC_OUTLINE_CONTRACT_EN if language == "en" else ATOMIC_OUTLINE_CONTRACT
    dynamic_contract = DYNAMIC_OUTLINE_CONTRACT_EN if language == "en" else DYNAMIC_OUTLINE_CONTRACT
    retry_prompt = (
        f"{user_prompt}\n\n{empty_instruction}"
        f"{atomic_contract}{dynamic_contract}{output_instruction}"
    )
    retried_text = runtime.llm_service.complete("planner", system_prompt, retry_prompt)
    return str(retried_text), True, _last_llm_finish_reason(runtime)


def _sanitize_status(value: str | None) -> str:
    if value in VALID_NODE_STATUSES:
        return value
    return "collecting"


def _sanitize_postwrite_verdict(value: str | None) -> str:
    if value in VALID_POSTWRITE_VERDICTS:
        return value
    return "pending"


def _sanitize_postwrite_failure_type(value: str | None) -> str:
    if value in VALID_POSTWRITE_FAILURE_TYPES:
        return value
    return "unclear"


def _sanitize_recovery_action(value: str | None) -> str:
    if value in VALID_RECOVERY_ACTIONS:
        return value
    return "none"


def _sanitize_retrieval_mode(value: str | None) -> str:
    if value in VALID_RETRIEVAL_MODES:
        return value
    return "baseline"


def _sanitize_outline_review_verdict(value: str | None) -> str:
    if value in VALID_OUTLINE_REVIEW_VERDICTS:
        return value
    return "pending"


def _sanitize_outline_refinement_status(value: str | None) -> str:
    if value in VALID_OUTLINE_REFINEMENT_STATUSES:
        return value
    return "needs_retrieval"


def _choose_recovery_action(*, failure_type: str, rewrite_available: bool, retrieval_available: bool) -> str:
    # Deterministic fallback only. Normal postwrite recovery is decided by Planner
    # from the Analyst's original findings, current draft, and bound evidence.
    del failure_type
    if rewrite_available:
        return "rewrite"
    if retrieval_available:
        return "targeted_retrieval"
    return "blocked"


def _latest_postwrite_analyst_raw_output(state: "ReportState", node_id: str) -> str:
    for log in reversed(state.get("run_logs", [])):
        if log.get("node_name") != "analyst":
            continue
        extra = dict(log.get("extra", {}) or {})
        if str(extra.get("mode", "")).strip() != "postwrite":
            continue
        if str(extra.get("node_id", "")).strip() != node_id:
            continue
        raw = str(extra.get("analyst_raw_output", "")).strip()
        if raw:
            return raw
    return ""


def _last_targeted_retrieval_added_no_evidence(state: "ReportState", node_id: str) -> bool:
    for log in reversed(state.get("run_logs", [])):
        if log.get("node_name") != "retriever":
            continue
        extra = dict(log.get("extra", {}) or {})
        if str(extra.get("node_id", "")).strip() != node_id:
            continue
        if str(extra.get("mode", "")).strip() != "targeted":
            continue
        try:
            return int(extra.get("new_bound_evidence_count", 0) or 0) <= 0
        except (TypeError, ValueError):
            return False
    return False


def _decide_postwrite_recovery_with_planner(
    *,
    state: "ReportState",
    runtime: "GraphRuntime",
    node_id: str,
    contract: dict[str, Any],
    rewrite_available: bool,
    retrieval_available: bool,
    rewrite_count: int,
    max_rewrites: int,
    postwrite_tavily_remaining: int,
    targeted_zero_query_streak: int,
    no_new_evidence_streak: int,
) -> tuple[str, str, bool]:
    """Ask Planner to choose rewrite / targeted_retrieval / blocked semantically."""
    if not rewrite_available and not retrieval_available:
        return "blocked", "No rewrite or targeted-retrieval capacity remains.", False

    node = next(
        (item for item in state.get("outline_nodes", []) if str(item.get("node_id", "")).strip() == node_id),
        {},
    )
    allowed_ids = unique_preserve_order(
        str(source_id).strip().upper()
        for source_id in (contract.get("allowed_evidence_ids") or state.get("node_evidence_map", {}).get(node_id, []))
        if str(source_id).strip()
    )
    cards = EvidenceRegistry(state.get("evidence_registry", [])).to_cards(allowed_ids) if allowed_ids else []
    analyst_raw = _latest_postwrite_analyst_raw_output(state, node_id)
    analyst_note = str(contract.get("postwrite_note", "")).strip()
    critical_issues = unique_preserve_order(
        str(item).strip() for item in contract.get("critical_quality_issues", []) if str(item).strip()
    )
    must_answer = [
        str(item).strip()
        for item in contract.get("must_answer_questions", node.get("open_questions", []))
        if str(item).strip()
    ]
    last_targeted_no_evidence = _last_targeted_retrieval_added_no_evidence(state, node_id)
    language = state_output_language(state)
    if language == "en":
        user_prompt = (
            f"Original user query:\n{state.get('user_query', '')}\n\nCurrent node id: {node_id}\n"
            f"Current node title: {contract.get('section_title') or node.get('title', '')}\nCurrent node goal: {contract.get('section_goal') or node.get('goal', '')}\n"
            "Must-answer questions:\n" + ("\n".join(f"- {item}" for item in must_answer) or "- none") + "\n\n"
            f"Latest draft:\n{state.get('draft_sections', {}).get(node_id, '')}\n\nRaw Analyst postwrite feedback:\n{analyst_raw or analyst_note or '- none'}\n\n"
            f"Structured failure_type: {contract.get('postwrite_failure_type', 'unclear')}\nCritical Quality Issues: {', '.join(critical_issues) or 'none'}\n\n"
            f"All evidence ids bound to this node: {', '.join(allowed_ids) or 'none'}\nBound evidence cards:\n{format_evidence_cards(cards)}\n\n"
            f"rewrite available: {'yes' if rewrite_available else 'no'}; used {rewrite_count}/{max_rewrites}.\n"
            f"targeted retrieval available: {'yes' if retrieval_available else 'no'}; postwrite Tavily remaining {postwrite_tavily_remaining}.\n"
            f"Consecutive targeted zero-query count: {max(0, int(targeted_zero_query_streak))}/2. Consecutive targeted no-new-bound-Evidence count in this recovery episode: {max(0, int(no_new_evidence_streak))}/2. Previous targeted retrieval added no new bound Evidence: {'yes' if last_targeted_no_evidence else 'no'}.\n"
        )
    else:
        user_prompt = (
        f"原始用户问题：\n{state.get('user_query', '')}\n\n"
        f"当前节点 id：{node_id}\n"
        f"当前节点标题：{contract.get('section_title') or node.get('title', '')}\n"
        f"当前节点目标：{contract.get('section_goal') or node.get('goal', '')}\n"
        f"必须回答的问题：\n"
        + ("\n".join(f"- {item}" for item in must_answer) or "- none")
        + "\n\n"
        f"当前最后草稿：\n{state.get('draft_sections', {}).get(node_id, '')}\n\n"
        f"Analyst 原始 postwrite 意见：\n{analyst_raw or analyst_note or '- none'}\n\n"
        f"结构化 failure_type：{contract.get('postwrite_failure_type', 'unclear')}\n"
        f"Critical Quality Issues：{', '.join(critical_issues) or 'none'}\n\n"
        f"当前节点全部绑定 evidence ids：{', '.join(allowed_ids) or 'none'}\n"
        f"绑定证据卡片：\n{format_evidence_cards(cards)}\n\n"
        f"rewrite 可用：{'yes' if rewrite_available else 'no'}；已使用 {rewrite_count}/{max_rewrites}。\n"
        f"targeted retrieval 可用：{'yes' if retrieval_available else 'no'}；postwrite Tavily 剩余 {postwrite_tavily_remaining}。\n"
        f"当前节点连续 targeted 0-query 次数：{max(0, int(targeted_zero_query_streak))}/2。\n"
        f"当前 recovery episode 连续 targeted 无新增绑定证据次数：{max(0, int(no_new_evidence_streak))}/2。\n"
        f"上一轮 targeted retrieval 是否没有新增绑定证据：{'yes' if last_targeted_no_evidence else 'no'}。\n"
        )
    try:
        raw = runtime.llm_service.complete(
            "planner",
            load_prompt("planner_postwrite_recovery.txt", language=language),
            user_prompt,
        )
    except Exception:
        if not runtime.config.offline_fallback:
            raise
        action = _choose_recovery_action(
            failure_type=str(contract.get("postwrite_failure_type", "unclear")),
            rewrite_available=rewrite_available,
            retrieval_available=retrieval_available,
        )
        return action, "Planner recovery call failed; used deterministic availability fallback.", True

    lowered = str(raw or "").strip().lower()
    match = re.search(r"\b(rewrite|targeted_retrieval|blocked)\b", lowered)
    action = match.group(1) if match else ""
    if action == "rewrite" and not rewrite_available:
        action = "targeted_retrieval" if retrieval_available else "blocked"
    elif action == "targeted_retrieval" and not retrieval_available:
        action = "rewrite" if rewrite_available else "blocked"
    elif action not in {"rewrite", "targeted_retrieval", "blocked"}:
        action = _choose_recovery_action(
            failure_type=str(contract.get("postwrite_failure_type", "unclear")),
            rewrite_available=rewrite_available,
            retrieval_available=retrieval_available,
        )
        return action, str(raw or "").strip(), True
    return action, str(raw or "").strip(), False


def _normalize_execution_questions(
    questions: list[str],
    *,
    title: str,
    goal: str,
) -> list[str]:
    """Preserve all non-empty Planner questions without adding, truncating, or merging them."""
    del title, goal
    return [str(question).strip() for question in questions if str(question).strip()]


def _ensure_execution_node_specs(
    *,
    section_title: str,
    section_goal: str,
    execution_nodes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the Planner's execution-node structure unchanged apart from empty records."""
    del section_title, section_goal
    specs: list[dict[str, Any]] = []
    for raw_node in execution_nodes:
        item = str(raw_node.get("item", "")).strip()
        if not item:
            continue
        specs.append(
            {
                "item": item,
                "questions": [
                    str(question).strip()
                    for question in raw_node.get("questions", [])
                    if str(question).strip()
                ],
                "search_goals": [
                    str(goal).strip()
                    for goal in raw_node.get("search_goals", [])
                    if str(goal).strip()
                ],
                "evidence_aliases": (
                    None
                    if raw_node.get("evidence_aliases") is None
                    else unique_preserve_order(
                        str(alias).strip().upper()
                        for alias in raw_node.get("evidence_aliases", [])
                        if str(alias).strip()
                    )
                ),
                "evidence_scope": _sanitize_evidence_scope(raw_node.get("evidence_scope")),
                "out_of_scope": unique_preserve_order(str(v).strip() for v in raw_node.get("out_of_scope", []) if str(v).strip()),
                "anti_overlap": unique_preserve_order(str(v).strip() for v in raw_node.get("anti_overlap", []) if str(v).strip()),
                "boundary_notes": unique_preserve_order(str(v).strip() for v in raw_node.get("boundary_notes", []) if str(v).strip()),
            }
        )
    return specs

def _writing_phase_ready(state: "ReportState") -> bool:
    """Return whether current evidence gaps no longer block normal writing.

    Search termination is controlled by the shared prewrite Tavily pool and the
    no-admission convergence rule, not by the legacy retrieval-round counter.
    """
    return state["iteration_count"] > 0 and not state["evidence_gaps"]


def _node_is_leaf(node: dict) -> bool:
    return bool(node.get("is_leaf", True))


def _sorted_outline_nodes(outline_nodes: list["OutlineNode"]) -> list["OutlineNode"]:
    return sorted(
        outline_nodes,
        key=lambda node: (
            int(node.get("order", 0)),
            int(node.get("depth", 1)),
            str(node.get("node_id", "")),
        ),
    )


def _select_current_node(outline_nodes: list["OutlineNode"], locked_node_ids: set[str] | None = None) -> str | None:
    locked_node_ids = locked_node_ids or set()
    ordered_nodes = _sorted_outline_nodes(outline_nodes)
    for node in ordered_nodes:
        if not _node_is_leaf(node):
            continue
        if node["node_id"] in locked_node_ids or node["status"] == "locked":
            continue
        dependencies = [dependency for dependency in node.get("dependencies", []) if dependency]
        if any(dependency not in locked_node_ids for dependency in dependencies):
            continue
        return node["node_id"]
    for node in ordered_nodes:
        if not _node_is_leaf(node):
            continue
        if node["node_id"] not in locked_node_ids and node["status"] != "locked":
            return node["node_id"]
    return None


def _estimate_coverage(status: str, bound_evidence_ids: list[str], state: "ReportState") -> float:
    if status == "locked":
        return 1.0
    if status == "drafted":
        return 0.85
    if status == "write_ready":
        return 0.7
    if status == "needs_deepen":
        return 0.35
    if bound_evidence_ids:
        return 0.55
    if state["evidence_registry"] and not state["evidence_gaps"]:
        return 0.45
    return 0.15


def _same_outline_structure(existing_nodes: list[dict], new_nodes: list["OutlineNode"]) -> bool:
    if len(existing_nodes) != len(new_nodes):
        return False
    existing_signature = [
        (
            node.get("node_id"),
            node.get("title"),
            node.get("goal"),
            node.get("parent_id"),
            bool(node.get("is_leaf", True)),
            int(node.get("depth", 1)),
            int(node.get("order", 0)),
        )
        for node in existing_nodes
    ]
    new_signature = [
        (
            node["node_id"],
            node["title"],
            node["goal"],
            node["parent_id"],
            bool(node.get("is_leaf", True)),
            int(node.get("depth", 1)),
            int(node.get("order", 0)),
        )
        for node in new_nodes
    ]
    return existing_signature == new_signature


def _select_relevant_retrieval_phrase(target: str, candidates: list[str]) -> str:
    normalized_candidates = unique_preserve_order([str(item).strip() for item in candidates if str(item).strip()])
    if not normalized_candidates:
        return ""
    target_terms = tokenize(target)
    ranked = sorted(
        enumerate(normalized_candidates),
        key=lambda pair: (
            len(target_terms.intersection(tokenize(pair[1]))),
            -pair[0],
        ),
        reverse=True,
    )
    return ranked[0][1]


def _build_search_goals(
    *,
    title: str,
    goal: str,
    selected_questions: list[str],
    retrieval_priorities: list[str],
    background_keywords: list[str],
) -> list[str]:
    """Legacy-only mechanical fallback; semantic search goals should come from Planner output."""
    del title, retrieval_priorities, background_keywords
    primary_question = selected_questions[0] if selected_questions else goal
    search_goals = [
        f"Find evidence that directly supports: {goal}",
        f"Gather sources that answer: {primary_question}",
    ]
    for companion_question in selected_questions[1:3]:
        search_goals.append(f"Gather sources that answer: {companion_question}")
    return unique_preserve_order(search_goals)[:5]


def _build_section_responsibility(*, title: str, execution_goal: str, language: str = "zh") -> str:
    """Generic structural fallback without guessing a semantic node role."""
    if language == "en":
        return f"Own the top-level section task for \"{title}\", focusing on: {execution_goal}."
    return f"负责“{title}”这一顶层章节任务，并围绕：{execution_goal}。"


def _build_structural_search_goals(
    *,
    title: str,
    responsibility: str,
    execution_node_ids: list[str],
    language: str = "zh",
) -> list[str]:
    if language == "en":
        execution_targets = ", ".join(execution_node_ids) or "its execution node"
        return [
            f'Maintain the section boundary for "{title}" and keep it aligned with this responsibility: {responsibility}',
            f"Delegate concrete evidence collection and writing to {execution_targets}.",
        ]
    execution_targets = ", ".join(execution_node_ids) or "its execution node"
    return [
        f"维持“{title}”的章节边界，并与以下职责保持一致：{responsibility}",
        f"将具体证据收集和写作交由 {execution_targets} 执行。",
    ]


def _build_top_level_boundary_notes(
    *,
    title: str,
    responsibility: str,
    execution_node_ids: list[str],
    dependencies: list[str],
    language: str = "zh",
) -> list[str]:
    if language == "en":
        notes = [
            f"Own the section-level task for \"{title}\" and keep it clearly distinct from peer sections.",
            f"Delegate concrete evidence use and prose drafting to {', '.join(execution_node_ids) or 'the execution nodes'}.",
        ]
        if dependencies:
            notes.append(f"Wait for upstream section context from {', '.join(dependencies)} before marking this section complete.")
        notes.append(f"Section responsibility: {responsibility}")
        return notes
    notes = [
        f"负责“{title}”的章节级任务，并保持其与同级章节清晰区分。",
        f"将具体证据使用和正文写作交由 {', '.join(execution_node_ids) or '执行节点'} 完成。",
    ]
    if dependencies:
        notes.append(f"在标记本章完成前，等待来自 {', '.join(dependencies)} 的上游章节上下文。")
    notes.append(f"章节职责： {responsibility}")
    return notes


def _build_boundary_notes(*, parent_title: str, dependencies: list[str], language: str = "zh") -> list[str]:
    """Generic fallback for legacy checkpoints; no keyword-based semantic classification."""
    if language == "en":
        notes = [f"Execute only the current leaf node's explicit task under \"{parent_title}\"; do not take over sibling-node responsibilities."]
        if dependencies:
            notes.append(f"Use upstream context from {', '.join(dependencies)} where relevant, without mechanically repeating earlier prose.")
        return notes
    notes = [f"只执行“{parent_title}”下当前叶子节点的明确任务，不替代兄弟节点职责。"]
    if dependencies:
        notes.append(f"可承接来自 {', '.join(dependencies)} 的上游上下文，但避免机械重复前文。")
    return notes


def _parse_report_title(plan_text: str) -> str:
    sections = _split_planner_sections(plan_text)
    raw_title = sections.get("Report Title", "").strip()
    if not raw_title:
        return ""
    for line in raw_title.splitlines():
        cleaned = re.sub(r"^(?:[-+*]\s+|#+\s+|\d+[.)]\s+)", "", line).strip()
        if cleaned:
            return cleaned.rstrip("。.")
    return ""

def _derive_global_thesis(plan_text: str, query: str) -> str:
    sections = _split_planner_sections(plan_text)
    research_goal = sections.get("Research Goal", "").strip()
    if research_goal:
        return research_goal
    return f"Answer '{query}' with a scoped, evidence-grounded report that separates framing, evidence, and risk."


def _derive_report_spine(outline_items: list[str]) -> str:
    parsed_titles = [split_title_goal(item)[0] for item in outline_items]
    if parsed_titles:
        return " -> ".join(parsed_titles)
    return "Frame the topic, examine evidence, and close on risks or implications."


def _derive_report_spine_from_blueprint(report_blueprint: dict[str, object]) -> str:
    top_level_sections = report_blueprint.get("top_level_sections", [])
    parsed_titles = [
        str(section.get("title", "")).strip()
        for section in top_level_sections
        if str(section.get("title", "")).strip()
    ]
    if parsed_titles:
        return " -> ".join(parsed_titles)
    return ""


def _render_dynamic_outline_status(
    plan_text: str,
    outline_version: int,
    current_node_id: str | None,
    outline_nodes: list["OutlineNode"],
    report_blueprint: dict[str, object],
) -> str:
    base_plan = plan_text.split("## Dynamic Outline Status", 1)[0].strip()
    status_lines = [
        "## Dynamic Outline Status",
        f"- Outline version: v{outline_version}",
        f"- Current node: {current_node_id or 'none'}",
    ]
    global_thesis = str(report_blueprint.get("global_thesis", "")).strip()
    report_spine = str(report_blueprint.get("report_spine", "")).strip()
    if global_thesis or report_spine:
        status_lines.extend(["", "## Blueprint Snapshot"])
        if global_thesis:
            status_lines.append(f"- Global thesis: {global_thesis}")
        if report_spine:
            status_lines.append(f"- Report spine: {report_spine}")
    for node in _sorted_outline_nodes(outline_nodes):
        node_kind = "leaf" if _node_is_leaf(node) else "section"
        status_lines.append(
            f"- {node['node_id']}: {node['title']} | kind={node_kind} | depth={node.get('depth', 1)} | status={node['status']} | evidence={len(node['bound_evidence_ids'])}"
        )
    return f"{base_plan}\n\n" + "\n".join(status_lines)


def _base_outline_text(value: Any) -> str:
    return str(value or "").split("## Dynamic Outline Status", 1)[0].strip()


def _append_outline_history_snapshot(
    *,
    state: "ReportState",
    plan_text: str,
    outline_version: int,
    outline_iteration_count: int,
    outline_nodes: list["OutlineNode"],
    report_blueprint: dict[str, Any],
    trigger: str,
) -> list[dict[str, Any]]:
    history = [
        copy.deepcopy(item)
        for item in (state.get("outline_history", []) or [])
        if isinstance(item, dict)
    ]
    previous_plan = _base_outline_text(state.get("research_plan", ""))
    if not history and previous_plan:
        history.append(
            {
                "history_index": 1,
                "outline_version": max(1, int(state.get("outline_version", 1) or 1)),
                "outline_iteration_count": max(0, int(state.get("outline_iteration_count", 0) or 0)),
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "trigger": "checkpoint_baseline",
                "research_plan": previous_plan,
                "outline_nodes": copy.deepcopy(state.get("outline_nodes", []) or []),
                "report_blueprint": copy.deepcopy(state.get("report_blueprint", {}) or {}),
                "outline_review_verdict": str(state.get("outline_review_verdict", "pending")),
            }
        )
    normalized_plan = _base_outline_text(plan_text)
    last_plan = _base_outline_text(history[-1].get("research_plan", "")) if history else ""
    if normalized_plan and normalized_plan != last_plan:
        history.append(
            {
                "history_index": len(history) + 1,
                "outline_version": max(1, int(outline_version or 1)),
                "outline_iteration_count": max(0, int(outline_iteration_count or 0)),
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "trigger": str(trigger or "planner_update"),
                "research_plan": normalized_plan,
                "outline_nodes": copy.deepcopy(outline_nodes),
                "report_blueprint": copy.deepcopy(report_blueprint),
                "outline_review_verdict": str(state.get("outline_review_verdict", "pending")),
            }
        )
    return history


def _persist_outline_history(runtime: "GraphRuntime", history: list[dict[str, Any]]) -> dict[str, str]:
    if not history:
        return {}
    try:
        directory = runtime.run_dir / "outline_versions"
        directory.mkdir(parents=True, exist_ok=True)
        manifest_path = directory / "outline_history.json"
        manifest_path.write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        for entry in history:
            history_index = max(1, int(entry.get("history_index", 1) or 1))
            outline_version = max(1, int(entry.get("outline_version", 1) or 1))
            stem = f"outline_h{history_index:03d}_v{outline_version:03d}"
            markdown_path = directory / f"{stem}.md"
            metadata_path = directory / f"{stem}.json"
            markdown_path.write_text(
                (
                    f"<!-- history_index={history_index}; outline_version={outline_version}; "
                    f"outline_iteration_count={entry.get('outline_iteration_count', 0)}; "
                    f"trigger={entry.get('trigger', '')}; saved_at={entry.get('saved_at', '')} -->\n\n"
                    f"{str(entry.get('research_plan', '')).strip()}\n"
                ),
                encoding="utf-8",
            )
            metadata_path.write_text(
                json.dumps(entry, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        latest = history[-1]
        return {
            "directory": str(directory),
            "manifest": str(manifest_path),
            "latest_markdown": str(
                directory
                / f"outline_h{int(latest.get('history_index', len(history))):03d}_v{int(latest.get('outline_version', 1)):03d}.md"
            ),
        }
    except Exception as exc:
        message = f"Failed to persist outline history artifacts: {type(exc).__name__}: {exc}"
        if runtime.experiment is not None:
            try:
                runtime.experiment.warn(
                    "outline_history_persist",
                    message,
                    {"run_dir": str(runtime.run_dir), "history_count": len(history)},
                )
            except Exception:
                pass
        _verbose_print(runtime, f"[PLANNER-WARN] {message}")
        return {}

def _last_run_log(state: "ReportState") -> tuple[str, dict[str, Any]]:
    if not state["run_logs"]:
        return "", {}
    last_log = state["run_logs"][-1]
    return str(last_log.get("node_name", "")), dict(last_log.get("extra", {}) or {})



def _get_contract_brief(existing_contract: dict[str, str]) -> str:
    return str(existing_contract.get("section_brief", "")).strip()


def _get_retrieval_brief(existing_contract: dict[str, str], section_brief: str) -> str:
    return section_brief or str(existing_contract.get("retrieval_brief", "")).strip()


def _derive_structural_status(child_nodes: list["OutlineNode"]) -> str:
    child_statuses = [child["status"] for child in child_nodes]
    if child_statuses and all(status in {"locked", "blocked"} for status in child_statuses):
        return "blocked" if "blocked" in child_statuses else "locked"
    if "needs_deepen" in child_statuses:
        return "needs_deepen"
    if "write_ready" in child_statuses:
        return "write_ready"
    if "drafted" in child_statuses:
        return "drafted"
    return "collecting"


def _build_initial_report_blueprint(
    state: "ReportState",
    *,
    plan_text: str,
    outline_items: list[str],
    core_questions: list[str],
    retrieval_priorities: list[str],
) -> dict[str, object]:
    language = state_output_language(state)
    top_level_sections: list[BlueprintSection] = []
    node_titles: dict[str, str] = {}
    node_goals: dict[str, str] = {}
    node_evidence_scopes: dict[str, str] = {}
    node_out_of_scope: dict[str, list[str]] = {}
    node_anti_overlap: dict[str, list[str]] = {}
    node_boundary_notes: dict[str, list[str]] = {}
    node_must_answer_questions: dict[str, list[str]] = {}
    node_search_goals: dict[str, list[str]] = {}
    node_dependencies: dict[str, list[str]] = {}
    node_evidence_ids: dict[str, list[str]] = {}
    valid_source_ids = {
        str(entry.get("source_id", "")).strip().upper()
        for entry in state.get("evidence_registry", [])
        if str(entry.get("source_id", "")).strip()
    }
    parsed_structure = _parse_outline_structure(plan_text, state["normalized_query"])
    structures_by_title: dict[str, list[dict[str, Any]]] = {}
    for section in parsed_structure:
        section_title, _ = split_title_goal(str(section.get("item", "")), language)
        structures_by_title.setdefault(section_title.casefold(), []).append(section)

    section_specs: list[dict[str, Any]] = []
    for item in outline_items:
        title, section_goal = split_title_goal(item, language)
        matching_structures = structures_by_title.get(title.casefold(), [])
        parsed_section = matching_structures.pop(0) if matching_structures else {}
        execution_specs = _ensure_execution_node_specs(
            section_title=title,
            section_goal=section_goal,
            execution_nodes=[dict(node) for node in parsed_section.get("execution_nodes", []) if isinstance(node, dict)],
        )
        if not execution_specs:
            raise ValueError(f"Planner section '{title}' has no executable child nodes.")
        section_specs.append({"title": title, "goal": section_goal, "execution_specs": execution_specs})

    del core_questions, retrieval_priorities
    leaf_index = 0
    previous_leaf_node_id: str | None = None
    for index, section_spec in enumerate(section_specs, start=1):
        title = str(section_spec["title"])
        section_goal = str(section_spec["goal"])
        execution_specs = list(section_spec["execution_specs"])
        root_node_id = f"S{index}"
        execution_node_ids = [f"N{leaf_index + offset}" for offset in range(1, len(execution_specs) + 1)]
        structural_dependencies = [f"S{index - 1}"] if index > 1 else []
        responsibility = _build_section_responsibility(title=title, execution_goal=section_goal, language=language)
        top_level_sections.append(
            BlueprintSection(
                node_id=root_node_id,
                title=title,
                responsibility=responsibility,
                execution_node_ids=execution_node_ids,
                dependencies=structural_dependencies,
                boundary_notes=_build_top_level_boundary_notes(
                    title=title,
                    responsibility=responsibility,
                    execution_node_ids=execution_node_ids,
                    dependencies=structural_dependencies,
                    language=language,
                ),
            )
        )
        for execution_spec, leaf_node_id in zip(execution_specs, execution_node_ids):
            leaf_title, leaf_goal = split_title_goal(str(execution_spec["item"]), language)
            questions = _normalize_execution_questions(
                [str(q) for q in execution_spec.get("questions", [])], title=leaf_title, goal=leaf_goal
            )
            search_goals = unique_preserve_order(
                str(goal).strip() for goal in execution_spec.get("search_goals", []) if str(goal).strip()
            )
            dependencies = [previous_leaf_node_id] if previous_leaf_node_id else []
            node_titles[leaf_node_id] = leaf_title
            node_goals[leaf_node_id] = leaf_goal
            node_evidence_scopes[leaf_node_id] = _sanitize_evidence_scope(execution_spec.get("evidence_scope"))
            node_out_of_scope[leaf_node_id] = unique_preserve_order(execution_spec.get("out_of_scope", []))
            node_anti_overlap[leaf_node_id] = unique_preserve_order(execution_spec.get("anti_overlap", []))
            node_boundary_notes[leaf_node_id] = unique_preserve_order(execution_spec.get("boundary_notes", []))
            node_must_answer_questions[leaf_node_id] = questions
            node_search_goals[leaf_node_id] = search_goals
            node_dependencies[leaf_node_id] = dependencies
            node_evidence_ids[leaf_node_id] = unique_preserve_order(
                source_id
                for source_id in (
                    _outline_evidence_alias_to_source_id(alias)
                    for alias in (execution_spec.get("evidence_aliases") or [])
                )
                if source_id in valid_source_ids
            )
            previous_leaf_node_id = leaf_node_id
            leaf_index += 1

    return ReportBlueprint(
        report_title=_parse_report_title(plan_text),
        global_thesis=_derive_global_thesis(plan_text, state["normalized_query"]),
        report_spine=_derive_report_spine(outline_items),
        top_level_sections=top_level_sections,
        scope_guardrails=list(DEFAULT_SCOPE_GUARDRAILS),
        style_constraints=list(DEFAULT_STYLE_CONSTRAINTS),
        node_titles=node_titles,
        node_goals=node_goals,
        node_evidence_scopes=node_evidence_scopes,
        node_out_of_scope=node_out_of_scope,
        node_anti_overlap=node_anti_overlap,
        node_boundary_notes=node_boundary_notes,
        node_must_answer_questions=node_must_answer_questions,
        node_search_goals=node_search_goals,
        node_dependencies=node_dependencies,
        node_evidence_ids=node_evidence_ids,
    ).model_dump()

def _build_legacy_blueprint_from_existing_outline(
    state: "ReportState",
    *,
    plan_text: str,
) -> dict[str, object] | None:
    """Migrate old checkpoints without reviving the removed role-classification mechanism."""
    raw_nodes = [dict(node) for node in state.get("outline_nodes", []) if isinstance(node, dict)]
    if not raw_nodes:
        return None
    ordered_nodes = _sorted_outline_nodes(raw_nodes)
    leaves = [node for node in ordered_nodes if bool(node.get("is_leaf", True))]
    if not leaves:
        return None
    nodes_by_id = {str(node.get("node_id", "")).strip(): node for node in ordered_nodes if str(node.get("node_id", "")).strip()}
    contracts = state.get("section_contracts", {}) or {}
    roots = [node for node in ordered_nodes if not bool(node.get("is_leaf", True))]
    top_level_sections: list[BlueprintSection] = []
    if roots:
        for index, root in enumerate(roots, start=1):
            root_id = str(root.get("node_id", "")).strip() or f"S{index}"
            execution_ids = [
                str(child_id).strip() for child_id in root.get("children_ids", [])
                if str(child_id).strip() in nodes_by_id and bool(nodes_by_id[str(child_id).strip()].get("is_leaf", True))
            ] or [
                str(node.get("node_id", "")).strip() for node in leaves
                if str(node.get("parent_id", "")).strip() == root_id
            ]
            if not execution_ids:
                continue
            title = str(root.get("title", "")).strip() or f"章节{index}"
            goal = str(root.get("goal", "")).strip()
            top_level_sections.append(BlueprintSection(
                node_id=root_id,
                title=title,
                responsibility=goal or f"完成“{title}”章节任务。",
                execution_node_ids=execution_ids,
                dependencies=[str(v).strip() for v in root.get("dependencies", []) if str(v).strip()],
                boundary_notes=[str(v).strip() for v in root.get("boundary_notes", []) if str(v).strip()],
            ))
    else:
        for index, leaf in enumerate(leaves, start=1):
            node_id = str(leaf.get("node_id", "")).strip()
            if not node_id:
                continue
            title = str(leaf.get("title", "")).strip() or f"章节{index}"
            goal = str(leaf.get("goal", "")).strip()
            top_level_sections.append(BlueprintSection(
                node_id=f"S{index}", title=title, responsibility=goal or f"完成“{title}”章节任务。",
                execution_node_ids=[node_id], dependencies=[f"S{index - 1}"] if index > 1 else [],
                boundary_notes=["由旧版检查点迁移，保留原执行节点及其问题。"],
            ))
    if not top_level_sections:
        return None

    node_titles: dict[str, str] = {}
    node_goals: dict[str, str] = {}
    node_evidence_scopes: dict[str, str] = {}
    node_out_of_scope: dict[str, list[str]] = {}
    node_anti_overlap: dict[str, list[str]] = {}
    node_boundary_notes: dict[str, list[str]] = {}
    node_questions: dict[str, list[str]] = {}
    node_search_goals: dict[str, list[str]] = {}
    node_dependencies: dict[str, list[str]] = {}
    node_evidence_ids: dict[str, list[str]] = {}
    for leaf in leaves:
        node_id = str(leaf.get("node_id", "")).strip()
        if not node_id:
            continue
        contract = dict(contracts.get(node_id, {}) or {})
        node_titles[node_id] = str(leaf.get("title", "")).strip() or str(contract.get("section_title", "")).strip() or node_id
        node_goals[node_id] = str(leaf.get("goal", "")).strip() or str(contract.get("section_goal", "")).strip()
        node_evidence_scopes[node_id] = _sanitize_evidence_scope(contract.get("evidence_scope") or leaf.get("evidence_scope"))
        node_out_of_scope[node_id] = unique_preserve_order(
            [str(v).strip() for v in leaf.get("out_of_scope", []) if str(v).strip()]
            + [str(v).strip() for v in contract.get("out_of_scope", []) if str(v).strip()]
        )
        node_anti_overlap[node_id] = unique_preserve_order(
            [str(v).strip() for v in leaf.get("anti_overlap", []) if str(v).strip()]
            + [str(v).strip() for v in contract.get("anti_overlap", []) if str(v).strip()]
        )
        node_boundary_notes[node_id] = unique_preserve_order(
            [str(v).strip() for v in leaf.get("boundary_notes", []) if str(v).strip()]
            + [str(v).strip() for v in contract.get("boundary_notes", []) if str(v).strip()]
        )
        node_questions[node_id] = unique_preserve_order(
            [str(v).strip() for v in leaf.get("open_questions", []) if str(v).strip()]
            + [str(v).strip() for v in contract.get("must_answer_questions", []) if str(v).strip()]
        )
        node_search_goals[node_id] = unique_preserve_order(
            [str(v).strip() for v in leaf.get("search_goals", []) if str(v).strip()]
            + [str(v).strip() for v in contract.get("search_goals", []) if str(v).strip()]
        )
        node_dependencies[node_id] = unique_preserve_order([str(v).strip() for v in leaf.get("dependencies", []) if str(v).strip()])
        # Legacy semantic-category metadata is intentionally ignored. Also avoid importing a
        # previous global allowed window into the node's local binding.
        node_evidence_ids[node_id] = unique_preserve_order(
            [str(v).strip().upper() for v in leaf.get("bound_evidence_ids", []) if str(v).strip()]
            + [str(v).strip().upper() for v in state.get("node_evidence_map", {}).get(node_id, []) if str(v).strip()]
        )

    return ReportBlueprint(
        report_title=_parse_report_title(plan_text),
        global_thesis=str((state.get("report_blueprint") or {}).get("global_thesis", "")).strip() or _derive_global_thesis(plan_text, state.get("normalized_query", "")),
        report_spine=_derive_report_spine_from_blueprint({"top_level_sections": [section.model_dump() for section in top_level_sections]}),
        top_level_sections=top_level_sections,
        scope_guardrails=list(DEFAULT_SCOPE_GUARDRAILS),
        style_constraints=list(DEFAULT_STYLE_CONSTRAINTS),
        node_titles=node_titles,
        node_goals=node_goals,
        node_evidence_scopes=node_evidence_scopes,
        node_out_of_scope=node_out_of_scope,
        node_anti_overlap=node_anti_overlap,
        node_boundary_notes=node_boundary_notes,
        node_must_answer_questions=node_questions,
        node_search_goals=node_search_goals,
        node_dependencies=node_dependencies,
        node_evidence_ids=node_evidence_ids,
    ).model_dump()

def _resolve_report_blueprint(
    state: "ReportState",
    *,
    plan_text: str,
    outline_items: list[str],
    core_questions: list[str],
    retrieval_priorities: list[str],
) -> dict[str, object]:
    language = state_output_language(state)
    existing_blueprint = state.get("report_blueprint") or {}
    if not existing_blueprint.get("top_level_sections") or not state.get("outline_nodes"):
        legacy = _build_legacy_blueprint_from_existing_outline(state, plan_text=plan_text)
        if legacy is not None:
            return legacy
        return _build_initial_report_blueprint(
            state, plan_text=plan_text, outline_items=outline_items,
            core_questions=core_questions, retrieval_priorities=retrieval_priorities,
        )

    existing_nodes_by_id = {str(node.get("node_id", "")): node for node in state.get("outline_nodes", [])}
    contracts = state.get("section_contracts", {}) or {}
    def map_dict(name: str) -> dict:
        raw = existing_blueprint.get(name) or {}
        return {str(k): v for k, v in raw.items() if str(k).strip()}
    existing_titles = map_dict("node_titles")
    existing_goals = map_dict("node_goals")
    existing_scopes = map_dict("node_evidence_scopes")
    existing_out = map_dict("node_out_of_scope")
    existing_anti = map_dict("node_anti_overlap")
    existing_boundary = map_dict("node_boundary_notes")
    existing_questions = map_dict("node_must_answer_questions")
    existing_search = map_dict("node_search_goals")
    existing_dependencies = map_dict("node_dependencies")
    existing_evidence = map_dict("node_evidence_ids")

    top_level_sections: list[BlueprintSection] = []
    node_titles: dict[str, str] = {}
    node_goals: dict[str, str] = {}
    node_evidence_scopes: dict[str, str] = {}
    node_out_of_scope: dict[str, list[str]] = {}
    node_anti_overlap: dict[str, list[str]] = {}
    node_boundary_notes: dict[str, list[str]] = {}
    node_questions: dict[str, list[str]] = {}
    node_search_goals: dict[str, list[str]] = {}
    node_dependencies: dict[str, list[str]] = {}
    node_evidence_ids: dict[str, list[str]] = {}

    for index, raw_section in enumerate(existing_blueprint.get("top_level_sections", []), start=1):
        raw_section = dict(raw_section)
        root_id = str(raw_section.get("node_id", "")).strip() or f"S{index}"
        root_node = existing_nodes_by_id.get(root_id, {})
        title = (
            str(raw_section.get("title", "")).strip()
            or str(root_node.get("title", "")).strip()
            or (f"Section {index}" if language == "en" else f"第{index}节")
        )
        execution_ids = unique_preserve_order(str(v).strip() for v in raw_section.get("execution_node_ids", []) if str(v).strip())
        if not execution_ids:
            execution_ids = unique_preserve_order(
                str(n.get("node_id", "")).strip() for n in state.get("outline_nodes", [])
                if str(n.get("parent_id", "")).strip() == root_id and bool(n.get("is_leaf", True))
            )
        if not execution_ids:
            continue
        deps = unique_preserve_order(str(v).strip() for v in raw_section.get("dependencies", []) if str(v).strip())
        responsibility = str(raw_section.get("responsibility", "")).strip() or str(root_node.get("goal", "")).strip()
        if not responsibility:
            first = execution_ids[0]
            fallback_goal = str(existing_goals.get(first) or contracts.get(first, {}).get("section_goal") or existing_nodes_by_id.get(first, {}).get("goal") or "").strip()
            fallback_execution_goal = fallback_goal or (
                f"Describe {title}." if language == "en" else f"说明{title}。"
            )
            responsibility = _build_section_responsibility(
                title=title,
                execution_goal=fallback_execution_goal,
                language=language,
            )
        boundary = unique_preserve_order(str(v).strip() for v in raw_section.get("boundary_notes", []) if str(v).strip()) or _build_top_level_boundary_notes(
            title=title, responsibility=responsibility, execution_node_ids=execution_ids, dependencies=deps,
            language=language,
        )
        top_level_sections.append(BlueprintSection(
            node_id=root_id, title=title, responsibility=responsibility,
            execution_node_ids=execution_ids, dependencies=deps, boundary_notes=boundary,
        ))

        for node_id in execution_ids:
            contract = dict(contracts.get(node_id, {}) or {})
            node = dict(existing_nodes_by_id.get(node_id, {}) or {})
            node_titles[node_id] = str(existing_titles.get(node_id) or contract.get("section_title") or node.get("title") or title).strip()
            node_goals[node_id] = str(
                existing_goals.get(node_id)
                or contract.get("section_goal")
                or node.get("goal")
                or (f"Describe {node_titles[node_id]}." if language == "en" else f"说明{node_titles[node_id]}。")
            ).strip()
            scope = _sanitize_evidence_scope(existing_scopes.get(node_id) or contract.get("evidence_scope") or node.get("evidence_scope"))
            node_evidence_scopes[node_id] = scope
            node_out_of_scope[node_id] = unique_preserve_order(existing_out.get(node_id) or contract.get("out_of_scope", []) or node.get("out_of_scope", []))
            node_anti_overlap[node_id] = unique_preserve_order(existing_anti.get(node_id) or contract.get("anti_overlap", []) or node.get("anti_overlap", []))
            node_boundary_notes[node_id] = unique_preserve_order(existing_boundary.get(node_id) or contract.get("boundary_notes", []) or node.get("boundary_notes", [])) or _build_boundary_notes(
                parent_title=title,
                dependencies=list(contract.get("dependencies", []) or node.get("dependencies", [])),
                language=language,
            )
            questions = list(existing_questions.get(node_id) or contract.get("must_answer_questions", []) or node.get("open_questions", []))
            node_questions[node_id] = _normalize_execution_questions(questions, title=node_titles[node_id], goal=node_goals[node_id])
            node_search_goals[node_id] = unique_preserve_order(existing_search.get(node_id) or contract.get("search_goals", []) or node.get("search_goals", [])) or _build_search_goals(
                title=node_titles[node_id], goal=node_goals[node_id], selected_questions=node_questions[node_id],
                retrieval_priorities=retrieval_priorities, background_keywords=state.get("background_keywords", []),
            )
            node_dependencies[node_id] = unique_preserve_order(existing_dependencies.get(node_id) or contract.get("dependencies", []) or node.get("dependencies", []))
            local_binding = unique_preserve_order(
                [str(v).strip().upper() for v in state.get("node_evidence_map", {}).get(node_id, []) if str(v).strip()]
                + [str(v).strip().upper() for v in node.get("bound_evidence_ids", []) if str(v).strip()]
                + [str(v).strip().upper() for v in (existing_evidence.get(node_id) or []) if str(v).strip()]
            )
            if scope == "local":
                local_binding = unique_preserve_order(local_binding + [str(v).strip().upper() for v in contract.get("allowed_evidence_ids", []) if str(v).strip()])
            node_evidence_ids[node_id] = local_binding

    return ReportBlueprint(
        report_title=str(existing_blueprint.get("report_title", "")).strip() or _parse_report_title(plan_text),
        global_thesis=str(existing_blueprint.get("global_thesis", "")).strip() or _derive_global_thesis(plan_text, state["normalized_query"]),
        report_spine=_derive_report_spine_from_blueprint({"top_level_sections": [s.model_dump() for s in top_level_sections]}) or str(existing_blueprint.get("report_spine", "")).strip() or _derive_report_spine(outline_items),
        top_level_sections=top_level_sections,
        scope_guardrails=unique_preserve_order(existing_blueprint.get("scope_guardrails", [])) or list(DEFAULT_SCOPE_GUARDRAILS),
        style_constraints=unique_preserve_order(existing_blueprint.get("style_constraints", [])) or list(DEFAULT_STYLE_CONSTRAINTS),
        node_titles=node_titles,
        node_goals=node_goals,
        node_evidence_scopes=node_evidence_scopes,
        node_out_of_scope=node_out_of_scope,
        node_anti_overlap=node_anti_overlap,
        node_boundary_notes=node_boundary_notes,
        node_must_answer_questions=node_questions,
        node_search_goals=node_search_goals,
        node_dependencies=node_dependencies,
        node_evidence_ids=node_evidence_ids,
    ).model_dump()

def _build_evidence_master_ledger_state(
    state: "ReportState",
    *,
    section_contracts: dict[str, "SectionContract"],
) -> dict[str, object]:
    existing_ledger = state.get("evidence_master_ledger") or {}
    master_source_ids = unique_preserve_order(
        [str(entry.get("source_id", "")).strip() for entry in state["evidence_registry"] if str(entry.get("source_id", "")).strip()]
    )
    master_source_id_set = set(master_source_ids)
    existing_allowed = existing_ledger.get("node_allowed_evidence_ids") or {}
    existing_goal_map = existing_ledger.get("node_search_goal_evidence_map") or {}
    existing_node_used = existing_ledger.get("node_used_evidence_ids") or {}
    existing_node_trace = existing_ledger.get("node_citation_trace") or {}
    node_allowed_evidence_ids: dict[str, list[str]] = {}
    node_search_goal_evidence_map: dict[str, dict[str, list[str]]] = {}
    node_used_evidence_ids: dict[str, list[str]] = {}
    node_citation_trace: dict[str, list[str]] = {}
    section_node_ids = set(section_contracts)

    for node_id, contract in section_contracts.items():
        if _sanitize_evidence_scope(contract.get("evidence_scope")) == "global":
            allowed_ids = list(master_source_ids)
        else:
            allowed_ids = unique_preserve_order(
                [str(source_id).strip() for source_id in contract.get("allowed_evidence_ids", []) if str(source_id).strip()]
            )
        # Permission is scope-aware, but local binding remains node-specific.
        node_allowed_evidence_ids[node_id] = list(allowed_ids)
        previous_goal_map = existing_goal_map.get(node_id, {})
        node_search_goal_evidence_map[node_id] = {}
        for goal in contract.get("search_goals", []):
            preserved_ids = [
                source_id
                for source_id in previous_goal_map.get(goal, [])
                if source_id in master_source_id_set
            ]
            node_search_goal_evidence_map[node_id][goal] = unique_preserve_order(preserved_ids)
        used_ids = [
            source_id
            for source_id in existing_node_used.get(node_id, [])
            if source_id in master_source_id_set and source_id in node_allowed_evidence_ids[node_id]
        ]
        if used_ids:
            node_used_evidence_ids[node_id] = unique_preserve_order(used_ids)
        trace_ids = [
            source_id
            for source_id in existing_node_trace.get(node_id, [])
            if source_id in master_source_id_set
        ]
        if trace_ids:
            node_citation_trace[node_id] = unique_preserve_order(trace_ids)

    # Preserve non-section buckets (for outline-level evidence seed mappings) while keeping only live source ids.
    for node_id, source_ids in existing_allowed.items():
        if node_id in section_node_ids:
            continue
        preserved_ids = [source_id for source_id in source_ids if source_id in master_source_id_set]
        if preserved_ids:
            node_allowed_evidence_ids[node_id] = unique_preserve_order(preserved_ids)

    for node_id, goal_map in existing_goal_map.items():
        if node_id in section_node_ids:
            continue
        preserved_goal_map: dict[str, list[str]] = {}
        for goal, source_ids in goal_map.items():
            filtered_ids = [source_id for source_id in source_ids if source_id in master_source_id_set]
            if filtered_ids:
                preserved_goal_map[str(goal)] = unique_preserve_order(filtered_ids)
        if preserved_goal_map:
            node_search_goal_evidence_map[node_id] = preserved_goal_map

    for node_id, source_ids in existing_node_used.items():
        if node_id in section_node_ids:
            continue
        preserved_ids = [source_id for source_id in source_ids if source_id in master_source_id_set]
        if preserved_ids:
            node_used_evidence_ids[str(node_id)] = unique_preserve_order(preserved_ids)

    for node_id, source_ids in existing_node_trace.items():
        preserved_ids = [source_id for source_id in source_ids if source_id in master_source_id_set]
        if preserved_ids:
            node_citation_trace[str(node_id)] = unique_preserve_order(preserved_ids)

    global_used_source_ids = [
        source_id
        for source_id in unique_preserve_order(existing_ledger.get("global_used_source_ids", []))
        if source_id in master_source_id_set
    ]

    return EvidenceMasterLedger(
        registry_key=str(existing_ledger.get("registry_key", "evidence_registry")).strip() or "evidence_registry",
        registry_semantics=str(existing_ledger.get("registry_semantics", "global_master_registry")).strip()
        or "global_master_registry",
        master_source_ids=master_source_ids,
        node_allowed_evidence_ids=node_allowed_evidence_ids,
        node_search_goal_evidence_map=node_search_goal_evidence_map,
        node_used_evidence_ids=node_used_evidence_ids,
        global_used_source_ids=global_used_source_ids,
        node_citation_trace=node_citation_trace,
    ).model_dump()


def _build_outline_state(
    state: "ReportState",
    *,
    report_blueprint: dict[str, object],
    locked_node_ids: list[str],
    blocked_node_ids: list[str],
    writing_phase_ready: bool,
    node_status_overrides: dict[str, str] | None = None,
    node_rewrite_counts: dict[str, int] | None = None,
    section_contract_overrides: dict[str, dict[str, Any]] | None = None,
    language: str = "zh",
) -> tuple[
    list["OutlineNode"],
    list[str],
    list[str],
    str | None,
    dict[str, list[str]],
    dict[str, "SectionContract"],
    dict[str, object],
    dict[str, object],
]:
    node_status_overrides = node_status_overrides or {}
    node_rewrite_counts = node_rewrite_counts or {}
    section_contract_overrides = section_contract_overrides or {}
    existing_nodes_by_id = {node["node_id"]: node for node in state["outline_nodes"]}
    existing_leaf_nodes_by_title = {
        node["title"]: node
        for node in state["outline_nodes"]
        if bool(node.get("is_leaf", True))
    }
    locked_node_id_set = set(locked_node_ids)
    blocked_node_id_set = set(blocked_node_ids)
    terminal_node_id_set = locked_node_id_set | blocked_node_id_set

    node_open_questions = {
        node_id: unique_preserve_order(questions)
        for node_id, questions in state["node_open_questions"].items()
    }
    outline_nodes: list[OutlineNode] = []
    root_node_ids: list[str] = []
    leaf_node_ids: list[str] = []
    section_briefs: dict[str, str] = {}
    retrieval_briefs: dict[str, str] = {}
    prewrite_completed_flags: dict[str, bool] = {}
    selected_evidence_ids_by_node: dict[str, list[str]] = {}
    last_written_selected_evidence_ids_by_node: dict[str, list[str]] = {}
    targeted_rewrite_required_flags: dict[str, bool] = {}
    prewrite_ready_to_write_flags: dict[str, bool] = {}
    prewrite_needs_baseline_flags: dict[str, bool] = {}
    evidence_limited_flags: dict[str, bool] = {}
    missing_inline_citation_flags: dict[str, bool] = {}
    critical_quality_issue_flags: dict[str, list[str]] = {}
    postwrite_verdicts: dict[str, str] = {}
    postwrite_notes: dict[str, str] = {}
    postwrite_failure_types: dict[str, str] = {}
    recovery_actions: dict[str, str] = {}
    global_scope_updates: dict[str, str] = {}
    global_scope_update_applied_flags: dict[str, bool] = {}
    blueprint_sections = [dict(section) for section in report_blueprint.get("top_level_sections", [])]
    blueprint_node_titles = {
        str(node_id): str(title)
        for node_id, title in (report_blueprint.get("node_titles") or {}).items()
    }
    blueprint_node_goals = {
        str(node_id): str(goal)
        for node_id, goal in (report_blueprint.get("node_goals") or {}).items()
    }
    blueprint_node_evidence_scopes = {
        str(node_id): _sanitize_evidence_scope(scope)
        for node_id, scope in (report_blueprint.get("node_evidence_scopes") or {}).items()
    }
    blueprint_node_out_of_scope = {
        str(node_id): unique_preserve_order(values or [])
        for node_id, values in (report_blueprint.get("node_out_of_scope") or {}).items()
    }
    blueprint_node_anti_overlap = {
        str(node_id): unique_preserve_order(values or [])
        for node_id, values in (report_blueprint.get("node_anti_overlap") or {}).items()
    }
    blueprint_node_boundary_notes = {
        str(node_id): unique_preserve_order(values or [])
        for node_id, values in (report_blueprint.get("node_boundary_notes") or {}).items()
    }
    blueprint_node_questions = {
        str(node_id): [str(question) for question in questions or [] if str(question).strip()]
        for node_id, questions in (report_blueprint.get("node_must_answer_questions") or {}).items()
    }
    blueprint_node_search_goals = {
        str(node_id): unique_preserve_order([str(goal) for goal in goals or []])
        for node_id, goals in (report_blueprint.get("node_search_goals") or {}).items()
    }
    blueprint_node_dependencies = {
        str(node_id): unique_preserve_order([str(dependency) for dependency in dependencies or []])
        for node_id, dependencies in (report_blueprint.get("node_dependencies") or {}).items()
    }
    valid_source_id_list = unique_preserve_order(
        str(entry.get("source_id", "")).strip().upper()
        for entry in state.get("evidence_registry", [])
        if str(entry.get("source_id", "")).strip()
    )
    valid_source_ids = set(valid_source_id_list)
    blueprint_node_evidence_ids = {
        str(node_id): unique_preserve_order(
            str(source_id).strip().upper()
            for source_id in source_ids or []
            if str(source_id).strip().upper() in valid_source_ids
        )
        for node_id, source_ids in (report_blueprint.get("node_evidence_ids") or {}).items()
        if str(node_id).strip()
    }
    leaf_order = 0
    previous_leaf_node_id: str | None = None

    for index, blueprint_section in enumerate(blueprint_sections, start=1):
        root_node_id = str(blueprint_section.get("node_id", "")).strip() or f"S{index}"
        title = str(blueprint_section.get("title", "")).strip() or f"Section {index}"
        structural_dependencies = unique_preserve_order(
            [str(node_id).strip() for node_id in blueprint_section.get("dependencies", []) if str(node_id).strip()]
        ) or ([f"S{index - 1}"] if index > 1 else [])
        execution_node_ids = unique_preserve_order(
            [str(node_id).strip() for node_id in blueprint_section.get("execution_node_ids", []) if str(node_id).strip()]
        )
        if not execution_node_ids:
            raise ValueError(
                f"Blueprint section '{root_node_id}' has no Planner-generated execution nodes."
            )
        section_responsibility = str(blueprint_section.get("responsibility", "")).strip()
        if not section_responsibility:
            fallback_goal = blueprint_node_goals.get(
                execution_node_ids[0],
                f"说明{title}。" if language == "zh" else f"Describe {title}.",
            )
            section_responsibility = _build_section_responsibility(
                title=title,
                execution_goal=fallback_goal,
                language=language,
            )
        section_boundary_notes = unique_preserve_order(
            [str(note).strip() for note in blueprint_section.get("boundary_notes", []) if str(note).strip()]
        ) or _build_top_level_boundary_notes(
            title=title,
            responsibility=section_responsibility,
            execution_node_ids=execution_node_ids,
            dependencies=structural_dependencies,
            language=language,
        )
        root_node_ids.append(root_node_id)
        outline_nodes.append(
            {
                "node_id": root_node_id,
                "title": title,
                "goal": section_responsibility,
                "parent_id": None,
                "children_ids": execution_node_ids,
                "depth": 1,
                "order": index,
                "is_leaf": False,
                "evidence_scope": "local",
                "search_goals": _build_structural_search_goals(
                    title=title,
                    responsibility=section_responsibility,
                    execution_node_ids=execution_node_ids,
                    language=language,
                ),
                "dependencies": structural_dependencies,
                "out_of_scope": [
                    "不要把顶层章节压缩成叶子节点级别的证据清单或正文草稿。"
                    if language == "zh"
                    else "Do not compress the top-level section into a leaf-node evidence list or prose draft."
                ],
                "anti_overlap": [
                    "保持本章职责与同级章节清晰区分。"
                    if language == "zh"
                    else "Keep this section's responsibility clearly distinct from peer sections."
                ],
                "boundary_notes": section_boundary_notes,
                "status": "collecting",
                "bound_evidence_ids": [],
                "open_questions": [],
                "coverage_score": 0.0,
                "revision_count": 0,
            }
        )

        for leaf_node_id in execution_node_ids:
            leaf_order += 1
            existing_node = existing_nodes_by_id.get(leaf_node_id, existing_leaf_nodes_by_title.get(title, {}))
            existing_contract = state["section_contracts"].get(leaf_node_id, {})
            contract_override = section_contract_overrides.get(leaf_node_id, {})
            leaf_title = (
                blueprint_node_titles.get(leaf_node_id)
                or str(existing_contract.get("section_title", "")).strip()
                or str(existing_node.get("title", "")).strip()
                or title
            )
            goal = (
                blueprint_node_goals.get(leaf_node_id)
                or str(existing_contract.get("section_goal", "")).strip()
                or str(existing_node.get("goal", "")).strip()
                or (f"说明{leaf_title}。" if language == "zh" else f"Describe {leaf_title}.")
            )
            evidence_scope = _sanitize_evidence_scope(
                blueprint_node_evidence_scopes.get(leaf_node_id)
                or existing_contract.get("evidence_scope")
                or existing_node.get("evidence_scope")
            )
            dependencies = unique_preserve_order(
                blueprint_node_dependencies.get(leaf_node_id)
                or list(existing_contract.get("dependencies", []))
                or list(existing_node.get("dependencies", []))
                or ([previous_leaf_node_id] if previous_leaf_node_id else [])
            )
            open_questions = list(
                blueprint_node_questions.get(leaf_node_id)
                or node_open_questions.get(leaf_node_id)
                or list(existing_node.get("open_questions", []))
            )
            if not open_questions:
                raise ValueError(
                    f"Execution node '{leaf_node_id}' has no Planner-generated must-answer questions."
                )
            open_questions = _normalize_execution_questions(
                open_questions,
                title=leaf_title,
                goal=goal,
            )
            search_goals = unique_preserve_order(
                blueprint_node_search_goals.get(leaf_node_id)
                or list(existing_contract.get("search_goals", []))
                or list(existing_node.get("search_goals", []))
            ) or _build_search_goals(
                title=leaf_title,
                goal=goal,
                selected_questions=open_questions,
                retrieval_priorities=[],
                background_keywords=state["background_keywords"],
            )
            out_of_scope = unique_preserve_order(
                blueprint_node_out_of_scope.get(leaf_node_id)
                or list(existing_contract.get("out_of_scope", []))
                or list(existing_node.get("out_of_scope", []))
            )
            anti_overlap = unique_preserve_order(
                blueprint_node_anti_overlap.get(leaf_node_id)
                or list(existing_contract.get("anti_overlap", []))
                or list(existing_node.get("anti_overlap", []))
                or ([f"不要重复“{title}”的完整顶层章节职责。"] if title and language == "zh" else [])
                or ([f"Do not repeat the complete top-level responsibility of \"{title}\"."] if title else [])
            )
            boundary_notes = unique_preserve_order(
                blueprint_node_boundary_notes.get(leaf_node_id)
                or list(existing_contract.get("boundary_notes", []))
                or list(existing_node.get("boundary_notes", []))
            ) or _build_boundary_notes(parent_title=title, dependencies=dependencies, language=language)
            if bool(state.get("outline_ready", False)):
                # Keep local binding separate from the effective Writer permission window.
                # A global contract may contain the entire Registry in allowed_evidence_ids;
                # never feed that effective window back into the node's local binding.
                bound_evidence_ids = unique_preserve_order(
                    list(state.get("node_evidence_map", {}).get(leaf_node_id, []))
                    + (
                        []
                        if _sanitize_evidence_scope(existing_contract.get("evidence_scope")) == "global"
                        else list(existing_contract.get("allowed_evidence_ids", []))
                    )
                    + list(existing_node.get("bound_evidence_ids", []))
                    + list(blueprint_node_evidence_ids.get(leaf_node_id, []))
                )
            elif leaf_node_id in blueprint_node_evidence_ids:
                bound_evidence_ids = list(blueprint_node_evidence_ids[leaf_node_id])
            else:
                bound_evidence_ids = unique_preserve_order(
                    state["node_evidence_map"].get(leaf_node_id, existing_node.get("bound_evidence_ids", []))
                )
            # The local binding stays node-specific. Effective permission is scope-aware:
            # global nodes may use the whole current Evidence Registry without rebinding it locally.
            effective_allowed_evidence_ids = (
                list(valid_source_id_list)
                if evidence_scope == "global"
                else list(bound_evidence_ids)
            )
            effective_allowed_id_set = set(effective_allowed_evidence_ids)
            selected_evidence_ids = list(effective_allowed_evidence_ids)
            raw_last_written_selected_evidence_ids = (
                contract_override.get("last_written_selected_evidence_ids", [])
                if "last_written_selected_evidence_ids" in contract_override
                else existing_contract.get("last_written_selected_evidence_ids", [])
            )
            last_written_selected_evidence_ids = unique_preserve_order(
                str(source_id).strip().upper()
                for source_id in raw_last_written_selected_evidence_ids
                if str(source_id).strip().upper() in effective_allowed_id_set
            )
            targeted_rewrite_required = (
                bool(contract_override.get("targeted_rewrite_required"))
                if "targeted_rewrite_required" in contract_override
                else bool(existing_contract.get("targeted_rewrite_required", False))
            )
            if "section_brief" in contract_override:
                section_brief = str(contract_override.get("section_brief", "")).strip()
            else:
                section_brief = _get_contract_brief(existing_contract)
            if "retrieval_brief" in contract_override:
                retrieval_brief = str(contract_override.get("retrieval_brief", "")).strip()
            else:
                retrieval_brief = _get_retrieval_brief(existing_contract, section_brief)
            prewrite_completed = (
                bool(contract_override.get("prewrite_completed"))
                if "prewrite_completed" in contract_override
                else bool(existing_contract.get("prewrite_completed", False))
            )
            prewrite_ready_to_write = (
                bool(contract_override.get("prewrite_ready_to_write"))
                if "prewrite_ready_to_write" in contract_override
                else bool(existing_contract.get("prewrite_ready_to_write", False))
            )
            prewrite_needs_baseline_retrieval = (
                bool(contract_override.get("prewrite_needs_baseline_retrieval"))
                if "prewrite_needs_baseline_retrieval" in contract_override
                else bool(existing_contract.get("prewrite_needs_baseline_retrieval", False))
            )
            if prewrite_needs_baseline_retrieval:
                prewrite_ready_to_write = False
                prewrite_completed = True
            if prewrite_ready_to_write:
                prewrite_completed = True
                prewrite_needs_baseline_retrieval = False
            evidence_limited = (
                bool(contract_override.get("evidence_limited"))
                if "evidence_limited" in contract_override
                else bool(existing_contract.get("evidence_limited", False))
            )
            missing_inline_citations = (
                bool(contract_override.get("missing_inline_citations"))
                if "missing_inline_citations" in contract_override
                else bool(existing_contract.get("missing_inline_citations", False))
            )
            critical_quality_issues = unique_preserve_order(
                str(item).strip()
                for item in (
                    contract_override.get("critical_quality_issues", [])
                    if "critical_quality_issues" in contract_override
                    else existing_contract.get("critical_quality_issues", [])
                )
                if str(item).strip()
            )
            if not section_brief:
                prewrite_ready_to_write = False
            has_draft = leaf_node_id in state["draft_sections"]
            postwrite_verdict = _sanitize_postwrite_verdict(
                str(contract_override.get("postwrite_verdict"))
                if "postwrite_verdict" in contract_override
                else existing_contract.get("postwrite_verdict")
            )
            postwrite_note = (
                str(contract_override.get("postwrite_note", "")).strip()
                if "postwrite_note" in contract_override
                else str(existing_contract.get("postwrite_note", "")).strip()
            )
            postwrite_failure_type = _sanitize_postwrite_failure_type(
                str(contract_override.get("postwrite_failure_type"))
                if "postwrite_failure_type" in contract_override
                else existing_contract.get("postwrite_failure_type")
            )
            recovery_action = _sanitize_recovery_action(
                str(contract_override.get("recovery_action"))
                if "recovery_action" in contract_override
                else existing_contract.get("recovery_action")
            )
            global_scope_update = (
                str(contract_override.get("global_scope_update", "")).strip()
                if "global_scope_update" in contract_override
                else str(existing_contract.get("global_scope_update", "")).strip()
            )
            global_scope_update_applied = (
                bool(contract_override.get("global_scope_update_applied"))
                if "global_scope_update_applied" in contract_override
                else bool(existing_contract.get("global_scope_update_applied", False))
            )
            if not has_draft and leaf_node_id not in locked_node_id_set:
                if recovery_action == "blocked":
                    if postwrite_verdict not in {"fail", "invalid"}:
                        postwrite_verdict = "invalid"
                    if not postwrite_note:
                        postwrite_note = "Node is blocked before drafting; additional evidence retrieval is capped."
                    if postwrite_failure_type not in {"evidence", "mixed", "unresolved", "unclear"}:
                        postwrite_failure_type = "evidence"
                    recovery_action = "blocked"
                else:
                    postwrite_verdict = "pending"
                    postwrite_note = ""
                    postwrite_failure_type = "none"
                    critical_quality_issues = []
                    recovery_action = "none"
                    global_scope_update = ""
                    global_scope_update_applied = False
            elif postwrite_verdict == "pass":
                postwrite_failure_type = "none"
                critical_quality_issues = []
                recovery_action = "none"

            section_briefs[leaf_node_id] = section_brief
            retrieval_briefs[leaf_node_id] = retrieval_brief
            prewrite_completed_flags[leaf_node_id] = prewrite_completed
            selected_evidence_ids_by_node[leaf_node_id] = list(selected_evidence_ids)
            last_written_selected_evidence_ids_by_node[leaf_node_id] = list(last_written_selected_evidence_ids)
            targeted_rewrite_required_flags[leaf_node_id] = targeted_rewrite_required
            prewrite_ready_to_write_flags[leaf_node_id] = prewrite_ready_to_write
            prewrite_needs_baseline_flags[leaf_node_id] = prewrite_needs_baseline_retrieval
            evidence_limited_flags[leaf_node_id] = evidence_limited
            missing_inline_citation_flags[leaf_node_id] = missing_inline_citations
            critical_quality_issue_flags[leaf_node_id] = critical_quality_issues
            postwrite_verdicts[leaf_node_id] = postwrite_verdict
            postwrite_notes[leaf_node_id] = postwrite_note
            postwrite_failure_types[leaf_node_id] = postwrite_failure_type
            recovery_actions[leaf_node_id] = recovery_action
            global_scope_updates[leaf_node_id] = global_scope_update
            global_scope_update_applied_flags[leaf_node_id] = global_scope_update_applied
            node_open_questions[leaf_node_id] = open_questions
            leaf_node_ids.append(leaf_node_id)
            outline_nodes.append(
                {
                    "node_id": leaf_node_id,
                    "title": leaf_title,
                    "goal": goal,
                    "parent_id": root_node_id,
                    "children_ids": [],
                    "depth": 2,
                    "order": leaf_order,
                    "is_leaf": True,
                    "evidence_scope": evidence_scope,
                    "search_goals": search_goals,
                    "dependencies": dependencies,
                    "out_of_scope": out_of_scope,
                    "anti_overlap": anti_overlap,
                    "boundary_notes": boundary_notes,
                    "status": "collecting",
                    "bound_evidence_ids": bound_evidence_ids,
                    "open_questions": open_questions,
                    "coverage_score": 0.0,
                    "revision_count": int(node_rewrite_counts.get(leaf_node_id, existing_node.get("revision_count", 0))),
                }
            )
            previous_leaf_node_id = leaf_node_id

    current_node_id = _select_current_node(outline_nodes, terminal_node_id_set)
    outline_nodes_by_id = {node["node_id"]: node for node in outline_nodes}
    for node in outline_nodes:
        if not _node_is_leaf(node):
            continue
        existing_status = _sanitize_status(
            node_status_overrides.get(
                node["node_id"],
                state["node_status"].get(node["node_id"], existing_nodes_by_id.get(node["node_id"], {}).get("status")),
            )
        )
        if node["node_id"] in locked_node_id_set:
            node["status"] = "locked"
        elif node["node_id"] in blocked_node_id_set:
            node["status"] = "blocked"
        elif (
            node["node_id"] == current_node_id
            and node["node_id"] in state["draft_sections"]
            and existing_status == "write_ready"
        ):
            node["status"] = "write_ready"
        elif (
            node["node_id"] == current_node_id
            and node["node_id"] in state["draft_sections"]
            and postwrite_verdicts.get(node["node_id"]) in {"fail", "invalid"}
        ):
            node["status"] = "needs_deepen"
        elif node["node_id"] in state["draft_sections"]:
            node["status"] = "drafted"
        elif (
            node["node_id"] == current_node_id
            and prewrite_completed_flags.get(node["node_id"], False)
            and prewrite_ready_to_write_flags.get(node["node_id"], False)
            and not prewrite_needs_baseline_flags.get(node["node_id"], False)
            and section_briefs.get(node["node_id"], "").strip()
        ):
            node["status"] = "write_ready"
        elif existing_status == "needs_deepen":
            node["status"] = "needs_deepen"
        else:
            node["status"] = "collecting"

    for root_node_id in root_node_ids:
        child_nodes = [outline_nodes_by_id[child_id] for child_id in outline_nodes_by_id[root_node_id]["children_ids"]]
        outline_nodes_by_id[root_node_id]["bound_evidence_ids"] = unique_preserve_order(
            source_id
            for child in child_nodes
            for source_id in child.get("bound_evidence_ids", [])
        )
        outline_nodes_by_id[root_node_id]["status"] = _derive_structural_status(child_nodes)

    section_contracts: dict[str, SectionContract] = {}
    for node in outline_nodes:
        node["coverage_score"] = _estimate_coverage(node["status"], node["bound_evidence_ids"], state)
        if not _node_is_leaf(node):
            continue
        section_contracts[node["node_id"]] = {
            "node_id": node["node_id"],
            "section_title": node["title"],
            "section_goal": node["goal"],
            "evidence_scope": _sanitize_evidence_scope(node.get("evidence_scope")),
            "search_goals": list(node["search_goals"]),
            "must_answer_questions": node["open_questions"],
            "dependencies": list(node["dependencies"]),
            "out_of_scope": list(node["out_of_scope"]),
            "anti_overlap": list(node["anti_overlap"]),
            "boundary_notes": list(node["boundary_notes"]),
            "allowed_evidence_ids": (
                list(valid_source_id_list)
                if _sanitize_evidence_scope(node.get("evidence_scope")) == "global"
                else list(node["bound_evidence_ids"])
            ),
            "selected_evidence_ids": list(selected_evidence_ids_by_node.get(node["node_id"], [])),
            "last_written_selected_evidence_ids": list(last_written_selected_evidence_ids_by_node.get(node["node_id"], [])),
            "targeted_rewrite_required": targeted_rewrite_required_flags.get(node["node_id"], False),
            "section_brief": section_briefs.get(node["node_id"], ""),
            "retrieval_brief": retrieval_briefs.get(node["node_id"], ""),
            "prewrite_completed": prewrite_completed_flags.get(node["node_id"], False),
            "prewrite_ready_to_write": prewrite_ready_to_write_flags.get(node["node_id"], False),
            "prewrite_needs_baseline_retrieval": prewrite_needs_baseline_flags.get(node["node_id"], False),
            "evidence_limited": evidence_limited_flags.get(node["node_id"], False),
            "missing_inline_citations": missing_inline_citation_flags.get(node["node_id"], False),
            "critical_quality_issues": critical_quality_issue_flags.get(node["node_id"], []),
            "postwrite_verdict": postwrite_verdicts.get(node["node_id"], "pending"),
            "postwrite_note": postwrite_notes.get(node["node_id"], ""),
            "postwrite_failure_type": postwrite_failure_types.get(node["node_id"], "none"),
            "recovery_action": recovery_actions.get(node["node_id"], "none"),
            "global_scope_update": global_scope_updates.get(node["node_id"], ""),
            "global_scope_update_applied": global_scope_update_applied_flags.get(node["node_id"], False),
        }

    report_blueprint = ReportBlueprint(
        report_title=str(report_blueprint.get("report_title", "")).strip(),
        global_thesis=str(report_blueprint.get("global_thesis", "")).strip(),
        report_spine=str(report_blueprint.get("report_spine", "")).strip(),
        top_level_sections=[
            BlueprintSection.model_validate(section)
            for section in report_blueprint.get("top_level_sections", [])
        ],
        scope_guardrails=list(report_blueprint.get("scope_guardrails", [])),
        style_constraints=list(report_blueprint.get("style_constraints", [])),
        node_titles={
            node["node_id"]: node["title"]
            for node in outline_nodes
            if _node_is_leaf(node)
        },
        node_goals={
            node["node_id"]: node["goal"]
            for node in outline_nodes
            if _node_is_leaf(node)
        },
        node_evidence_scopes={
            node["node_id"]: _sanitize_evidence_scope(node.get("evidence_scope"))
            for node in outline_nodes
            if _node_is_leaf(node)
        },
        node_out_of_scope={
            node["node_id"]: list(node["out_of_scope"])
            for node in outline_nodes
            if _node_is_leaf(node)
        },
        node_anti_overlap={
            node["node_id"]: list(node["anti_overlap"])
            for node in outline_nodes
            if _node_is_leaf(node)
        },
        node_boundary_notes={
            node["node_id"]: list(node["boundary_notes"])
            for node in outline_nodes
            if _node_is_leaf(node)
        },
        node_must_answer_questions={
            node["node_id"]: list(node["open_questions"])
            for node in outline_nodes
            if _node_is_leaf(node)
        },
        node_search_goals={
            node["node_id"]: list(node["search_goals"])
            for node in outline_nodes
            if _node_is_leaf(node)
        },
        node_dependencies={
            node["node_id"]: list(node["dependencies"])
            for node in outline_nodes
            if _node_is_leaf(node)
        },
        node_evidence_ids={
            node["node_id"]: list(node["bound_evidence_ids"])
            for node in outline_nodes
            if _node_is_leaf(node)
        },
    ).model_dump()
    evidence_master_ledger = _build_evidence_master_ledger_state(
        state,
        section_contracts=section_contracts,
    )

    return (
        _sorted_outline_nodes(outline_nodes),
        root_node_ids,
        leaf_node_ids,
        current_node_id,
        node_open_questions,
        section_contracts,
        report_blueprint,
        evidence_master_ledger,
    )


def _research_time_context(state: "ReportState") -> tuple[str, int]:
    research_current_date = str(state.get("research_current_date", "")).strip()
    research_current_year = int(state.get("research_current_year", 0) or 0)
    if not research_current_date or research_current_year <= 0:
        research_now = datetime.now().astimezone()
        research_current_date = research_now.date().isoformat()
        research_current_year = research_now.year
    return research_current_date, research_current_year


def _build_outline_replan_prompt(state: "ReportState", runtime: "GraphRuntime") -> str:
    language = state_output_language(state)
    research_current_date, research_current_year = _research_time_context(state)
    current_plan = _base_outline_text(state.get("research_plan", ""))
    seed_ids = set(
        unique_preserve_order(
            [str(item).strip().upper() for item in state.get("global_seed_evidence_ids", []) if str(item).strip()]
            + [str(item).strip().upper() for item in state.get("outline_last_new_evidence_ids", []) if str(item).strip()]
        )
    )
    evidence_lines: list[str] = []
    unnamed_source = "Untitled source" if language == "en" else "未命名来源"
    no_summary = "No summary" if language == "en" else "无摘要"
    for entry in state.get("evidence_registry", []):
        source_id = str(entry.get("source_id", "")).strip().upper()
        if source_id not in seed_ids:
            continue
        evidence_lines.append(
            f"- {_outline_evidence_alias(source_id)} | {str(entry.get('title', '')).strip() or unnamed_source} | "
            f"{truncate(str(entry.get('snippet', '')).strip(), 360) or no_summary}"
        )
    new_ids = {str(item).strip().upper() for item in state.get("outline_last_new_evidence_ids", []) if str(item).strip()}
    new_evidence_lines = [line for line in evidence_lines if any(f"{_outline_evidence_alias(source_id)} |" in line for source_id in new_ids)]
    raw_review = str(state.get("outline_review_raw", "")).strip()
    current_leaf_count = sum(
        1
        for node in state.get("outline_nodes", [])
        if bool(node.get("is_leaf", True))
    )
    if language == "en":
        compact_instruction = (
            "Compact-outline is enabled. Prefer to keep the revised leaf-node count stable or reduce it; "
            "for compound questions, first split or rewrite Questions within the existing node instead of automatically adding nodes. "
            "Add a new node only when it requires a genuinely independent source type, retrieval path, and prose structure; "
            "whenever adding one, also check whether existing nodes can be merged or deleted."
            if bool(state.get("compact_outline", False))
            else (
                "Compact-outline is not enabled. During revision, check both directions: merge or delete duplicate content that shares the same source path and task; "
                "and appropriately split overloaded nodes that clearly mix independent evidence systems, retrieval paths, or prose tasks. "
                "The node count may increase or decrease with genuine research boundaries. Do not compress independent tasks merely to stay compact, "
                "and do not mechanically expand the outline merely to appear detailed."
            )
        )
    else:
        compact_instruction = (
            "当前启用 compact-outline。修订后的叶子节点数量应优先保持稳定或减少；"
            "面对复合问题先在原节点内拆分或重写 Question，不要自动新增节点。"
            "只有真正独立的来源类型、检索路径和正文结构才允许新增节点；新增时必须同时检查可合并或删除的旧节点。"
            if bool(state.get("compact_outline", False))
            else (
                "当前未启用 compact-outline。修订时同时检查两类问题：重复、同源同任务内容应合并或删除；"
                "明显混合独立证据体系、检索路径或正文任务的过载节点应适度拆分。节点数量可随真实研究边界增加或减少，"
                "不要为了保持紧凑而压缩独立任务，也不要为了显得细致而机械扩张。"
            )
        )
    node_index_lines = "\n".join(
        f"- {str(node.get('node_id', '')).strip()}: {str(node.get('title', '')).strip() or ('Unnamed node' if language == 'en' else '未命名节点')}"
        for node in state.get("outline_nodes", [])
        if bool(node.get("is_leaf", True)) and str(node.get("node_id", "")).strip()
    ) or "- none"
    last_node_name, last_extra = _last_run_log(state)
    source_context = (
        "Retriever 刚刚返回了新证据。请先依据这些新证据更新完整大纲。该新版本会在执行下一轮 search 或 finalize 之前固定交给 Outline Analyst 评审；你仍应原样输出自己当前建议的 Next Action，代码不会改写它，但这一建议不会绕过本轮 Analyst 检查。"
        if last_node_name == "retriever" and str(last_extra.get("mode", "")) == "outline_global"
        else "Analyst 刚刚返回了原始评审意见。请结合原始任务、已执行检索历史、当前证据和剩余预算，自行判断下一步是 search、review 还是 finalize。"
    )
    retrieval_history_text = format_outline_query_history(
        state,
        source_id_formatter=_outline_evidence_alias,
        language=language,
    )
    retrieval_usage = dict(state.get("retrieval_usage_summary", {}) or {})
    outline_tavily_used = max(0, int(retrieval_usage.get("outline_tavily_call_count", 0) or 0))
    outline_tavily_budget = max(0, int(runtime.config.max_tavily_calls_outline))
    outline_tavily_remaining = max(0, outline_tavily_budget - outline_tavily_used)
    outline_refinement_completed = max(0, int(state.get("outline_iteration_count", 0) or 0))
    outline_refinement_max = max(
        0,
        int(state.get("max_outline_refinement_rounds", DEFAULT_MAX_OUTLINE_REFINEMENT_ROUNDS) or 0),
    )
    outline_refinement_remaining = max(0, outline_refinement_max - outline_refinement_completed)
    outline_round_pending = bool(state.get("outline_retrieval_round_pending", False))
    outline_round_query_count = max(
        0, int(state.get("outline_retrieval_round_query_count", 0) or 0)
    )
    active_round_number = outline_refinement_completed + 1 if outline_round_pending else 0
    outline_refinement_remaining_after_active_round = max(
        0,
        outline_refinement_max
        - outline_refinement_completed
        - (1 if outline_round_pending else 0),
    )
    if outline_round_pending:
        round_budget_text = (
            f"当前第 {active_round_number} 轮真实检索正在结算（本轮实际 query_count={outline_round_query_count}）。"
            "Retriever 返回后的 Planner 证据吸收、随后 Analyst 评审，以及 Analyst revise 后必要的 Planner 最终修订都属于同一轮，不重复计数。"
            f"只有这条闭环完成、本轮最终大纲形成后，已完成轮次才会 +1；本轮结算后还可开始 {outline_refinement_remaining_after_active_round} 轮新的真实检索。"
        )
    else:
        round_budget_text = (
            "当前没有待结算的真实检索轮。单纯的 Planner 结构调整或 Analyst review 不会单独消耗研究更新轮次；"
            "只有新的 outline_global Retriever 实际执行至少 1 个 query，才会开启下一轮可计数的研究更新。"
        )
    if language == "en":
        source_context = (
            "Retriever has just returned new Evidence. Update the complete outline from it before the mandatory Outline Analyst review. Return your recommended Next Action unchanged; code will not rewrite it, but it cannot bypass this review."
            if last_node_name == "retriever" and str(last_extra.get("mode", "")) == "outline_global"
            else "Analyst has just returned raw review feedback. Decide search, review, or finalize from the original task, executed history, current Evidence, and remaining resources."
        )
        round_budget_text = (
            f"Real retrieval round {active_round_number} is closing (query_count={outline_round_query_count}); Planner absorption, Analyst review, and any necessary final Planner revision all belong to this same round. After it closes, {outline_refinement_remaining_after_active_round} new real-retrieval round(s) may begin."
            if outline_round_pending
            else "No real-retrieval round is pending. Planner structural changes and Analyst review alone do not consume a round; a new round begins only when outline_global Retriever executes at least one query."
        )
        return (
            f"Original user query (highest priority; no revision may lose or weaken an explicit requirement):\n{state['user_query']}\n\n"
            f"Unified research time reference: {research_current_date} ({research_current_year}). Continue to interpret current/latest/recent against it, verify the latest release, and distinguish release year, underlying data period, and effective date. Do not shift the research window because an older item appeared first.\n\n"
            f"Background normalized query (supplementary only; original query prevails):\n{state['normalized_query']}\n\nCurrent complete outline:\n{current_plan or 'none'}\n\n"
            f"System-assigned leaf-node index (only for interpreting Analyst N identifiers):\n{node_index_lines}\n\nRound source: {source_context}\n\n"
            f"Outline-stage Tavily budget: total {outline_tavily_budget}; used {outline_tavily_used}; remaining {outline_tavily_remaining}. Research-update rounds: maximum {outline_refinement_max}; completed {outline_refinement_completed}; remaining by settled rounds {outline_refinement_remaining}. {round_budget_text} At the cap, start no new real search; converge to review/finalize from Evidence, history, and Analyst feedback, or preserve a genuinely unresolved core limitation. Rounds are not targets and do not lower core standards.\n\n"
            f"Executed outline-retrieval history (original problem/query and actual new Evidence; no increment does not mean objective nonexistence):\n{retrieval_history_text}\n\n"
            f"New Evidence this round:\n{chr(10).join(new_evidence_lines) or '- none'}\n\nAll admitted compact Evidence:\n{chr(10).join(evidence_lines) or '- none'}\n\n"
            f"Raw Analyst feedback:\n{raw_review or '- none'}\n\nCurrent leaf count: {current_leaf_count}. {compact_instruction}\n\n"
            "Before revision, confirm the minimum common definition needed for the core answer. Use evidence-grounded public-disclosure or incomparability limits instead of expanding a complete matrix. Output one complete replacement outline. Keep unaffected valid parts stable. Directly delete, merge, split, rename, reorder, or revise nodes, Questions, and Evidence bindings only where needed. Recheck the original query before any structural change: duplicates, low-value branches, absorbed structures, and invalid research paths may go; explicit requested objects, scope, must-answer questions, and priorities may not disappear because Evidence is thin, retrieval is difficult, or convergence is desired. Adjust method, reduce claim strength, state a limitation, or continue search instead. If a fixed finite object set is now supportable, instantiate and retain the actual objects and definition in the outline rather than a future selection plan. Do not return a patch, explain changes, or rely on code to repair semantics. Write all natural-language content in English."
        )
    return (
        f"原始用户问题（最高优先级，任何修订都不得丢失或弱化其中的明确要求）：\n{state['user_query']}\n\n"
        f"本次研究的统一时间基准：{research_current_date}（{research_current_year}年）。对于‘目前’、‘当前’、‘最新’、‘最近几年’等相对时间表达，必须继续以这一时间基准解释。不要预设某个历史年份就是最新；涉及年度榜单、报告、统计、评级、法规或数据库版本时，要核验最新发布版本，并区分发布/版次年份、底层数据年度或统计期和生效日期。不得因为先找到较旧资料就把研究时间窗口整体后移。\n\n"
        f"Background 规范化问题（仅作补充理解和消歧，若与原始问题冲突，以原始问题为准）：\n{state['normalized_query']}\n\n"
        f"当前完整大纲：\n{current_plan or 'none'}\n\n"
        f"系统分配的叶子节点编号索引（仅用于理解 Analyst 对 N 编号的引用）：\n{node_index_lines}\n\n"
        f"本轮来源：{source_context}\n\n"
        f"大纲阶段 Tavily 检索预算：总计 {outline_tavily_budget} 次；已使用 {outline_tavily_used} 次；剩余 {outline_tavily_remaining} 次。\n"
        f"大纲研究更新轮次：上限 {outline_refinement_max} 轮；已完成 {outline_refinement_completed} 轮；按已结算轮次计算尚余 {outline_refinement_remaining} 轮。{round_budget_text} 如果已完成轮次达到上限，不要再发起新的真实检索；应利用现有证据、检索历史和 Analyst 意见收敛到 review 或 finalize，若核心任务仍无法可靠回答则如实保留限制。轮次不是要求必须用满，也不能单独作为降低核心任务标准的理由。\n\n"
        f"已执行的大纲检索历史（模型原始 problem/query 与实际新增证据记录；未产生新增证据不等于资料不存在）：\n{retrieval_history_text}\n\n"
        f"本轮新增证据：\n{chr(10).join(new_evidence_lines) or '- none'}\n\n"
        f"全部已接纳证据精简索引：\n{chr(10).join(evidence_lines) or '- none'}\n\n"
        f"Analyst 原始意见：\n{raw_review or '- none'}\n\n"
        f"当前叶子节点数量：{current_leaf_count}。{compact_instruction}\n\n"
        "修订前先确认回答用户核心问题所需的最小共同口径。公开未披露、不适用、主体不同或不可比较的字段，"
        "若已有证据足以支持限制说明，应写入口径或限制分析，不要继续扩展成完整交叉矩阵。\n\n"
        "请输出一份完整替换大纲。没有被新证据或 Analyst 意见影响的有效部分应保持稳定；"
        "需要调整时由你直接删除、合并、拆分、重写、重命名、重排或修改节点、问题和 Evidence 绑定；"
        "重复且共享任务/证据路径的内容应收敛，明显过载且包含独立证据体系、检索路径或正文任务的节点应适度拆分，节点数量不是越少越好也不是越多越好。"
        "删除、合并或重组前必须重新对照原始用户问题：重复内容、无价值旁支、已被其他章节完整吸收的结构、"
        "以及你后来确认不合理的研究路径可以删除；但原始用户明确要求回答的研究对象、比较范围、必须回答的问题和重点任务不能因为证据不足、检索困难或为了收敛而从大纲中消失。"
        "如果这类用户明确任务暂时缺少充分证据，应调整回答方式、降低结论强度、注明公开信息限制或继续检索，而不是删除任务本身。"
        "如果新证据表明用户问题中的某个分类、口径或前提存在歧义、不可直接量化或与权威资料不完全一致，可以修正事实前提和回答方法，但不能把用户要求回答的对象或维度替换成更容易回答的相邻问题；大纲中必须仍然保留一条实际回应该原始要求的路径，例如给出可支持的近似分析、可比范围、无法直接量化的原因及证据边界。"
        "如果某个未解决问题会显著影响后续研究对象、范围或比较口径，可以优先考虑补充该问题，但不要求必须完全解决后才能研究其他内容。若继续检索该前置问题的预期增益已经较低，应保留当前不确定性并继续整体研究，而不是为了锁定前置条件反复搜索；由你依据任务语义判断依赖关系，不按章节编号机械排序。"
        "如果这个前置问题是有限、可枚举的核心对象集合，而现有证据已经足以形成操作性集合，你必须在本轮完整大纲中直接写出实际对象及主要口径/必要局限；不要继续只写‘后续整理、确认、筛选对象’的 Search Goal 或 Question。为保持既有两级大纲格式，把对象集合紧凑写入承担对象定义的执行节点任务描述，不新增第三层列表、自定义字段或新的输出结构。少量不会实质改变下游研究的边界不确定，应作为局限保留。若上一版当前大纲已经显式列出固定对象集合，本版也必须继续显式保留；只有新证据确实支持替换、增删或修改口径时才更新，不能在没有新证据的情况下退回成‘前十公司’‘相关对象’‘主要机构’等模糊描述。开放主题或非固定样本任务不要人为制造对象清单。"
        "不要返回 patch，不要解释修改过程，不要依赖代码修补你的输出。"
    )



def _outline_evidence_alias(source_id: str) -> str:
    normalized = str(source_id or "").strip().upper()
    match = re.fullmatch(r"S(\d+)", normalized)
    return f"E{match.group(1)}" if match else normalized


def _outline_evidence_alias_to_source_id(alias: str) -> str:
    normalized = str(alias or "").strip().upper()
    match = re.fullmatch(r"E(\d+)", normalized)
    return f"S{match.group(1)}" if match else normalized


def _state_for_complete_outline_replacement(state: "ReportState") -> dict[str, Any]:
    """Return a state view with all old node-scoped outline data removed.

    A successful Planner replan returns a complete replacement outline, not a
    patch.  Node ids such as ``N1`` may be reused for entirely different topics,
    so carrying old questions, evidence bindings, counters, briefs, or drafts
    into the new outline can silently mix two plans.  Keep global evidence and
    run-level diagnostics, but rebuild every node-scoped structure from the new
    Planner output.
    """
    replacement_state: dict[str, Any] = dict(state)
    replacement_state.update(
        {
            "outline_nodes": [],
            "root_node_ids": [],
            "leaf_node_ids": [],
            "current_node_id": None,
            "node_status": {},
            "node_rewrite_counts": {},
            "node_targeted_retrieval_counts": {},
            "node_targeted_zero_query_streaks": {},
            "node_postwrite_recovery_no_new_evidence_streaks": {},
            "node_baseline_retrieval_counts": {},
            "node_no_admission_counts": {},
            "node_retrieval_memory": {},
            "node_evidence_map": {},
            "section_contracts": {},
            "node_review_notes": {},
            "node_open_questions": {},
            "locked_node_ids": [],
            "blocked_node_ids": [],
            "draft_sections": {},
            "node_used_evidence_ids": {},
            "node_citation_trace": {},
            "citation_validation_errors": [],
            "outline_evidence_binding_candidates": {},
        }
    )

    # A complete Planner replacement may reuse S1/S2/... for different semantics.
    # Keep the append-only retrieval diagnostics/query history as the factual record,
    # but do not mechanically transfer per-section attempt counts across outline versions.
    replacement_state["outline_target_evidence_map"] = {
        "GLOBAL": list((state.get("outline_target_evidence_map", {}) or {}).get("GLOBAL", []))
    } if (state.get("outline_target_evidence_map", {}) or {}).get("GLOBAL") else {}
    replacement_state["outline_target_attempt_counts"] = {}

    existing_ledger = dict(state.get("evidence_master_ledger", {}) or {})
    replacement_state["evidence_master_ledger"] = {
        "registry_key": str(existing_ledger.get("registry_key", "evidence_registry")),
        "registry_semantics": str(existing_ledger.get("registry_semantics", "global_master_registry")),
        "master_source_ids": list(existing_ledger.get("master_source_ids", [])),
        "node_allowed_evidence_ids": {
            "GLOBAL": list((existing_ledger.get("node_allowed_evidence_ids", {}) or {}).get("GLOBAL", []))
        } if (existing_ledger.get("node_allowed_evidence_ids", {}) or {}).get("GLOBAL") else {},
        "node_search_goal_evidence_map": {},
        "node_used_evidence_ids": {},
        "global_used_source_ids": list(existing_ledger.get("global_used_source_ids", [])),
        "node_citation_trace": {},
    }
    return replacement_state



def _normalize_global_scope_update(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    if normalized in {"none", "无", "无。", "n/a", "na", "not applicable", "no update"}:
        return ""
    return text


def _blueprint_leaf_order(report_blueprint: dict[str, object]) -> list[str]:
    ordered: list[str] = []
    for section in report_blueprint.get("top_level_sections", []) or []:
        if not isinstance(section, dict):
            continue
        ordered.extend(
            str(node_id).strip()
            for node_id in section.get("execution_node_ids", []) or []
            if str(node_id).strip()
        )
    return unique_preserve_order(ordered)


def _scope_sync_future_node_ids(
    state: "ReportState",
    report_blueprint: dict[str, object],
    *,
    locked_node_ids: list[str],
    blocked_node_ids: list[str],
) -> list[str]:
    terminal = set(locked_node_ids) | set(blocked_node_ids)
    drafted = {str(node_id) for node_id, draft in (state.get("draft_sections", {}) or {}).items() if str(draft).strip()}
    return [
        node_id
        for node_id in _blueprint_leaf_order(report_blueprint)
        if node_id not in terminal and node_id not in drafted
    ]


def _scope_sync_protected_nodes_unchanged(
    *,
    old_plan_text: str,
    new_plan_text: str,
    state: "ReportState",
    report_blueprint: dict[str, object],
    protected_node_ids: list[str],
) -> bool:
    """Mechanical equality guard: scope_sync must not rewrite non-future leaf contracts."""
    old_structure = _parse_outline_structure(old_plan_text, state.get("normalized_query", ""))
    new_structure = _parse_outline_structure(new_plan_text, state.get("normalized_query", ""))
    old_specs = [node for section in old_structure for node in section.get("execution_nodes", []) if isinstance(node, dict)]
    new_specs = [node for section in new_structure for node in section.get("execution_nodes", []) if isinstance(node, dict)]
    order = _blueprint_leaf_order(report_blueprint)
    if len(old_specs) != len(new_specs) or len(order) != len(old_specs):
        return False
    protected = set(protected_node_ids)
    for index, node_id in enumerate(order):
        if node_id not in protected:
            continue
        old_spec = old_specs[index]
        new_spec = new_specs[index]
        comparable_old = {
            "item": str(old_spec.get("item", "")).strip(),
            "questions": [str(v).strip() for v in old_spec.get("questions", []) if str(v).strip()],
            "search_goals": [str(v).strip() for v in old_spec.get("search_goals", []) if str(v).strip()],
            "evidence_scope": _sanitize_evidence_scope(old_spec.get("evidence_scope")),
        }
        comparable_new = {
            "item": str(new_spec.get("item", "")).strip(),
            "questions": [str(v).strip() for v in new_spec.get("questions", []) if str(v).strip()],
            "search_goals": [str(v).strip() for v in new_spec.get("search_goals", []) if str(v).strip()],
            "evidence_scope": _sanitize_evidence_scope(new_spec.get("evidence_scope")),
        }
        if comparable_old != comparable_new:
            return False
    return True


def _apply_scope_sync_payload(
    *,
    state: "ReportState",
    report_blueprint: dict[str, object],
    payload: dict[str, Any],
    locked_node_ids: list[str],
    blocked_node_ids: list[str],
) -> tuple[str, dict[str, object], list[str]]:
    """Mechanically validate/apply Planner scope_sync output to future nodes only."""
    updated_plan = _base_outline_text(payload.get("updated_research_plan", ""))
    if not updated_plan:
        raise ValueError("scope_sync Planner output is missing updated_research_plan.")
    schema_errors = _planner_schema_errors(updated_plan)
    if schema_errors:
        raise ValueError("scope_sync updated_research_plan failed Planner schema: " + " | ".join(schema_errors))
    old_plan = _base_outline_text(state.get("research_plan", ""))
    old_structure = _parse_outline_structure(old_plan, state.get("normalized_query", ""))
    new_structure = _parse_outline_structure(updated_plan, state.get("normalized_query", ""))
    if len(old_structure) != len(new_structure):
        raise ValueError("scope_sync cannot change top-level section count.")
    old_leaf_count = sum(len(section.get("execution_nodes", [])) for section in old_structure)
    new_leaf_count = sum(len(section.get("execution_nodes", [])) for section in new_structure)
    if old_leaf_count != new_leaf_count:
        raise ValueError("scope_sync cannot add or remove execution nodes.")
    future_ids = set(_scope_sync_future_node_ids(
        state, report_blueprint, locked_node_ids=locked_node_ids, blocked_node_ids=blocked_node_ids
    ))
    protected_ids = [node_id for node_id in _blueprint_leaf_order(report_blueprint) if node_id not in future_ids]
    if not _scope_sync_protected_nodes_unchanged(
        old_plan_text=old_plan,
        new_plan_text=updated_plan,
        state=state,
        report_blueprint=report_blueprint,
        protected_node_ids=protected_ids,
    ):
        raise ValueError("scope_sync attempted to change a locked, blocked, drafted, or otherwise non-future node.")
    live_source_ids = {
        str(entry.get("source_id", "")).strip().upper()
        for entry in state.get("evidence_registry", [])
        if str(entry.get("source_id", "")).strip()
    }
    patched = copy.deepcopy(report_blueprint)
    map_fields = {
        "section_title": "node_titles",
        "section_goal": "node_goals",
        "must_answer_questions": "node_must_answer_questions",
        "search_goals": "node_search_goals",
        "boundary_notes": "node_boundary_notes",
        "anti_overlap": "node_anti_overlap",
        "out_of_scope": "node_out_of_scope",
        "evidence_scope": "node_evidence_scopes",
        "evidence_ids": "node_evidence_ids",
    }
    for field in map_fields.values():
        patched.setdefault(field, {})
    applied_ids: list[str] = []
    evidence_updates_by_node: dict[str, list[str]] = {}
    for raw_update in payload.get("node_updates", []) or []:
        if not isinstance(raw_update, dict):
            continue
        node_id = str(raw_update.get("node_id", "")).strip()
        if node_id not in future_ids:
            raise ValueError(f"scope_sync may update only future unwritten nodes; rejected '{node_id}'.")
        for input_field, blueprint_field in map_fields.items():
            if input_field not in raw_update:
                continue
            value = raw_update.get(input_field)
            if input_field == "evidence_scope":
                normalized = str(value or "").strip().lower()
                if normalized not in VALID_EVIDENCE_SCOPES:
                    raise ValueError(f"scope_sync node '{node_id}' has invalid evidence_scope '{value}'.")
                patched[blueprint_field][node_id] = normalized
            elif input_field == "evidence_ids":
                requested_ids = unique_preserve_order(
                    str(source_id).strip().upper()
                    for source_id in (value or [])
                    if str(source_id).strip()
                )
                unknown_ids = [source_id for source_id in requested_ids if source_id not in live_source_ids]
                if unknown_ids:
                    raise ValueError(
                        f"scope_sync node '{node_id}' references unknown evidence_ids: {', '.join(unknown_ids)}."
                    )
                patched[blueprint_field][node_id] = requested_ids
                evidence_updates_by_node[node_id] = list(requested_ids)
            elif input_field in {"must_answer_questions", "search_goals", "boundary_notes", "anti_overlap", "out_of_scope"}:
                patched[blueprint_field][node_id] = unique_preserve_order(
                    str(item).strip() for item in (value or []) if str(item).strip()
                )
            else:
                text = str(value or "").strip()
                if text:
                    patched[blueprint_field][node_id] = text
        applied_ids.append(node_id)

    # The full plan and node_updates are two serializations of the same Planner decision.
    # Validate their mechanical agreement so state cannot fork silently.
    old_specs = [node for section in old_structure for node in section.get("execution_nodes", []) if isinstance(node, dict)]
    new_specs = [node for section in new_structure for node in section.get("execution_nodes", []) if isinstance(node, dict)]
    leaf_order = _blueprint_leaf_order(report_blueprint)
    if len(leaf_order) != len(new_specs):
        raise ValueError("scope_sync plan/blueprint leaf order is inconsistent.")
    if [str(section.get("item", "")).strip() for section in old_structure] != [
        str(section.get("item", "")).strip() for section in new_structure
    ]:
        raise ValueError("scope_sync cannot rewrite top-level section semantics.")
    for index, node_id in enumerate(leaf_order):
        new_spec = new_specs[index]
        new_title, new_goal = split_title_goal(str(new_spec.get("item", "")))
        if str((patched.get("node_titles") or {}).get(node_id, "")).strip() != new_title:
            raise ValueError(f"scope_sync plan/node_updates disagree on title for '{node_id}'.")
        if str((patched.get("node_goals") or {}).get(node_id, "")).strip() != new_goal:
            raise ValueError(f"scope_sync plan/node_updates disagree on goal for '{node_id}'.")
        if list((patched.get("node_must_answer_questions") or {}).get(node_id, [])) != [
            str(v).strip() for v in new_spec.get("questions", []) if str(v).strip()
        ]:
            raise ValueError(f"scope_sync plan/node_updates disagree on questions for '{node_id}'.")
        if list((patched.get("node_search_goals") or {}).get(node_id, [])) != [
            str(v).strip() for v in new_spec.get("search_goals", []) if str(v).strip()
        ]:
            raise ValueError(f"scope_sync plan/node_updates disagree on search goals for '{node_id}'.")
        if _sanitize_evidence_scope((patched.get("node_evidence_scopes") or {}).get(node_id)) != _sanitize_evidence_scope(new_spec.get("evidence_scope")):
            raise ValueError(f"scope_sync plan/node_updates disagree on evidence_scope for '{node_id}'.")
        plan_evidence_ids = unique_preserve_order(
            _outline_evidence_alias_to_source_id(alias)
            for alias in (new_spec.get("evidence_aliases") or [])
        )
        unknown_plan_evidence_ids = [source_id for source_id in plan_evidence_ids if source_id not in live_source_ids]
        if unknown_plan_evidence_ids:
            raise ValueError(
                f"scope_sync research_plan node '{node_id}' references unknown Evidence IDs: "
                + ", ".join(unknown_plan_evidence_ids)
                + "."
            )
        structured_evidence_ids = unique_preserve_order(
            str(source_id).strip().upper()
            for source_id in (patched.get("node_evidence_ids") or {}).get(node_id, [])
            if str(source_id).strip()
        )
        if plan_evidence_ids != structured_evidence_ids:
            source = "node_updates" if node_id in evidence_updates_by_node else "existing structured binding"
            raise ValueError(
                f"scope_sync research_plan/blueprint evidence binding disagrees for '{node_id}': "
                f"plan={plan_evidence_ids or []}, {source}={structured_evidence_ids or []}."
            )
        old_spec = old_specs[index]
        for spec_key, blueprint_key in (
            ("boundary_notes", "node_boundary_notes"),
            ("anti_overlap", "node_anti_overlap"),
            ("out_of_scope", "node_out_of_scope"),
        ):
            old_values = [str(v).strip() for v in old_spec.get(spec_key, []) if str(v).strip()]
            new_values = [str(v).strip() for v in new_spec.get(spec_key, []) if str(v).strip()]
            if new_values != old_values and list((patched.get(blueprint_key) or {}).get(node_id, [])) != new_values:
                raise ValueError(f"scope_sync plan/node_updates disagree on {spec_key} for '{node_id}'.")
    return updated_plan, patched, unique_preserve_order(applied_ids)


def _parse_scope_sync_payload(raw: object) -> dict[str, Any]:
    if isinstance(raw, str):
        parsed = json.loads(raw or "{}")
    elif isinstance(raw, dict):
        parsed = dict(raw)
    else:
        raise ValueError(f"scope_sync Planner output must be a JSON object, got {type(raw).__name__}.")
    if not isinstance(parsed, dict):
        raise ValueError("scope_sync Planner output must decode to a JSON object.")
    node_updates = parsed.get("node_updates", [])
    if node_updates is not None and not isinstance(node_updates, list):
        raise ValueError("scope_sync node_updates must be a JSON array.")
    return parsed


def _build_scope_sync_repair_prompt(
    *,
    base_prompt: str,
    failed_output: object,
    validation_errors: list[str],
    language: str = "zh",
) -> str:
    error_lines = "\n".join(f"- {error}" for error in validation_errors) or "- unknown validation failure"
    if isinstance(failed_output, str):
        failed_text = failed_output
    else:
        failed_text = json.dumps(failed_output, ensure_ascii=False, indent=2)
    if language == "en":
        return (
            f"{base_prompt}\n\nThis is a scope_sync Repair generation. The prior output failed JSON/schema/state-consistency validation. Repair only the listed errors. Do not expand the Global Scope Update's effect, add affected nodes, create research tasks or Search Goals, or make semantic changes. Fill a missing field only when necessary to restore consistency for the same node. Return only complete JSON.\n\nValidation errors:\n{error_lines}\n\nFailed scope_sync output:\n{failed_text}"
        )
    return (
        f"{base_prompt}\n\n"
        "这是 scope_sync 的 Repair generation。上一份输出已经返回，但没有通过 JSON/schema/状态一致性校验。\n"
        "只修复下面明确列出的错误，不要扩大 Global Scope Update 的影响范围，不要增加新的受影响节点，"
        "不要新增研究任务、检索目标或语义变化。只有为恢复 research_plan 与结构化状态的一致性所必需时，"
        "才补齐同一节点缺失的字段。仍然只返回完整 JSON。\n\n"
        f"Validation errors:\n{error_lines}\n\n"
        f"Failed scope_sync output:\n{failed_text}"
    )


def _build_scope_sync_fresh_prompt(base_prompt: str, language: str = "zh") -> str:
    if language == "en":
        return (
            f"{base_prompt}\n\nThis is a scope_sync Fresh regeneration. Discard every invalid prior output completely and do not reuse, patch, or guess from it. Generate one complete scope_sync JSON from the last consistent research plan/report blueprint, the original Global Scope Update, current Evidence Registry, and eligible future nodes only. Do not expand synchronization scope and obey every original hard constraint."
        )
    return (
        f"{base_prompt}\n\n"
        "这是 scope_sync 的 Fresh regeneration。彻底丢弃此前任何未通过校验的输出，不要沿用、修补或猜测其内容。"
        "只根据上面这份 scope_sync 前最后一致的完整 research plan / report blueprint、原始 Global Scope Update、"
        "当前 Evidence Registry 和允许同步的未来节点，从头生成一份完整 scope_sync JSON。"
        "不得扩大同步范围，仍然遵守所有原始硬约束。"
    )


def _run_scope_sync_with_planner(
    *,
    state: "ReportState",
    runtime: "GraphRuntime",
    report_blueprint: dict[str, object],
    passed_node_id: str,
    global_scope_update: str,
    locked_node_ids: list[str],
    blocked_node_ids: list[str],
) -> tuple[str, dict[str, object], list[str], str, dict[str, Any]]:
    future_ids = _scope_sync_future_node_ids(
        state, report_blueprint, locked_node_ids=locked_node_ids, blocked_node_ids=blocked_node_ids
    )
    if not future_ids:
        return (
            _base_outline_text(state.get("research_plan", "")),
            copy.deepcopy(report_blueprint),
            [],
            "no_future_nodes",
            {
                "status": "applied",
                "attempt_count": 0,
                "failure_reason": "",
                "attempt_errors": [],
                "original_global_scope_update": global_scope_update,
            },
        )
    source_ids = [
        str(entry.get("source_id", "")).strip()
        for entry in state.get("evidence_registry", [])
        if str(entry.get("source_id", "")).strip()
    ]
    evidence_cards = EvidenceRegistry(state.get("evidence_registry", [])).to_cards(source_ids)
    passed_draft = str((state.get("draft_sections", {}) or {}).get(passed_node_id, "")).strip()
    language = state_output_language(state)
    if language == "en":
        base_user_prompt = (
            "Mode: scope_sync\n\n"
            f"Original user query:\n{state.get('user_query', '')}\n\nCurrent complete research plan:\n{_base_outline_text(state.get('research_plan', ''))}\n\n"
            f"Current report blueprint:\n{json.dumps(report_blueprint, ensure_ascii=False, indent=2)}\n\nNode that just passed postwrite: {passed_node_id}\n"
            f"Its prose:\n{passed_draft}\n\nAnalyst Global Scope Update:\n{global_scope_update}\n\nLocked nodes: {json.dumps(locked_node_ids, ensure_ascii=False)}\n"
            f"Blocked nodes: {json.dumps(blocked_node_ids, ensure_ascii=False)}\nEligible future unwritten nodes: {json.dumps(future_ids, ensure_ascii=False)}\n\n"
            f"Current Evidence Registry:\n{format_evidence_cards(evidence_cards) or '- none'}"
        )
    else:
        base_user_prompt = (
        "Mode: scope_sync\n\n"
        f"原始用户问题：\n{state.get('user_query', '')}\n\n"
        f"当前完整 research plan：\n{_base_outline_text(state.get('research_plan', ''))}\n\n"
        f"当前 report blueprint：\n{json.dumps(report_blueprint, ensure_ascii=False, indent=2)}\n\n"
        f"刚刚 postwrite pass 的节点：{passed_node_id}\n"
        f"该节点正文：\n{passed_draft}\n\n"
        f"Analyst Global Scope Update：\n{global_scope_update}\n\n"
        f"已 locked 节点：{json.dumps(locked_node_ids, ensure_ascii=False)}\n"
        f"已 blocked 节点：{json.dumps(blocked_node_ids, ensure_ascii=False)}\n"
        f"允许同步的未来未写作节点：{json.dumps(future_ids, ensure_ascii=False)}\n\n"
        f"当前 Evidence Registry：\n{format_evidence_cards(evidence_cards) or '- none'}"
        )
    system_prompt = load_prompt("planner_scope_sync.txt", language=language)
    pre_sync_plan = _base_outline_text(state.get("research_plan", ""))
    pre_sync_blueprint = copy.deepcopy(report_blueprint)
    attempt_errors: list[str] = []
    failed_output: object = ""
    successful_raw = ""

    prompts = [base_user_prompt]
    for attempt_index in range(3):
        if attempt_index == 1:
            prompts.append(
                _build_scope_sync_repair_prompt(
                    base_prompt=base_user_prompt,
                    failed_output=failed_output,
                    validation_errors=attempt_errors[-1:],
                    language=language,
                )
            )
        elif attempt_index == 2:
            prompts.append(_build_scope_sync_fresh_prompt(base_user_prompt, language))

        # Network/API retry behavior remains owned by llm_service.complete_json.
        # Only a returned-but-invalid scope_sync result enters this recovery chain.
        raw = runtime.llm_service.complete_json("planner", system_prompt, prompts[attempt_index])
        failed_output = raw
        try:
            payload = _parse_scope_sync_payload(raw)
            updated_plan, updated_blueprint, applied_ids = _apply_scope_sync_payload(
                state=state,
                report_blueprint=copy.deepcopy(pre_sync_blueprint),
                payload=payload,
                locked_node_ids=locked_node_ids,
                blocked_node_ids=blocked_node_ids,
            )
            successful_raw = str(raw or "")
            return (
                updated_plan,
                updated_blueprint,
                applied_ids,
                successful_raw,
                {
                    "status": "applied",
                    "attempt_count": attempt_index + 1,
                    "failure_reason": "",
                    "attempt_errors": list(attempt_errors),
                    "original_global_scope_update": global_scope_update,
                },
            )
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            stage = ("normal", "repair", "fresh")[attempt_index]
            attempt_errors.append(f"{stage}: {truncate(str(exc), 1000)}")
            _verbose_print(
                runtime,
                f"[PLANNER] scope_sync validation failed stage={stage} attempt={attempt_index + 1}/3: "
                f"{truncate(str(exc), 500)}",
            )

    # All returned outputs failed validation. Discard them and continue from the
    # last complete, internally consistent pre-sync state. No partial payload is applied.
    return (
        pre_sync_plan,
        pre_sync_blueprint,
        [],
        "",
        {
            "status": "degraded",
            "attempt_count": 3,
            "failure_reason": attempt_errors[-1] if attempt_errors else "scope_sync_validation_failed",
            "attempt_errors": list(attempt_errors),
            "original_global_scope_update": global_scope_update,
        },
    )


def run_planner(state: "ReportState", runtime: "GraphRuntime") -> dict:
    started_at = datetime.now(timezone.utc)
    language = state_output_language(state)
    mode = "initialize" if not state["outline_nodes"] else "update"
    status = "ok"
    extra: dict[str, Any] = {"mode": mode}
    compact_outline = bool(state.get("compact_outline", False))
    requested_section_limit = (
        _extract_requested_section_limit(
            state["user_query"],
            state["normalized_query"],
        )
        if compact_outline
        else None
    )
    section_limit_instruction = (
        (
            f" The number of top-level sections must not exceed {requested_section_limit}; this is a hard constraint."
            if language == "en"
            else f" 一级章节不得超过 {requested_section_limit} 个；这是硬约束。"
        )
        if requested_section_limit
        else ""
    )
    compact_outline_instruction = (
        " 当前启用 compact-outline：只设置完成任务所必需的章节和叶子节点；"
        "一个叶子节点可以容纳共享主要来源、检索路径和正文结构的多个原子 Question，避免过度拆分。"
        if compact_outline
        else ""
    )
    research_current_date, research_current_year = _research_time_context(state)

    last_node_name_at_entry, last_extra_at_entry = _last_run_log(state)
    outline_retrieval_round_pending_at_entry = bool(
        state.get("outline_retrieval_round_pending", False)
    )
    outline_retrieval_round_query_count_at_entry = max(
        0, int(state.get("outline_retrieval_round_query_count", 0) or 0)
    )
    outline_round_closing_after_analyst = bool(
        mode == "update"
        and not bool(state.get("outline_ready", False))
        and outline_retrieval_round_pending_at_entry
        and last_node_name_at_entry == "analyst"
        and str(last_extra_at_entry.get("mode", "")) == "outline_review"
    )
    outline_review_pass_at_entry = (
        mode == "update"
        and not bool(state.get("outline_ready", False))
        and last_node_name_at_entry == "analyst"
        and str(last_extra_at_entry.get("mode", "")) == "outline_review"
        and _sanitize_outline_review_verdict(state.get("outline_review_verdict")) == "pass"
    )
    outline_update_source = (
        last_node_name_at_entry == "retriever"
        and str(last_extra_at_entry.get("mode", "")) == "outline_global"
    ) or (
        last_node_name_at_entry == "analyst"
        and str(last_extra_at_entry.get("mode", "")) == "outline_review"
    )
    outline_replan_requested = (
        mode == "update"
        and not bool(state.get("outline_ready", False))
        and outline_update_source
        and not outline_review_pass_at_entry
    )
    outline_refinement_count_at_entry = max(0, int(state.get("outline_iteration_count", 0) or 0))
    outline_refinement_max_at_entry = max(
        0,
        int(state.get("max_outline_refinement_rounds", DEFAULT_MAX_OUTLINE_REFINEMENT_ROUNDS) or 0),
    )
    outline_replan_blocked_by_limit_at_entry = bool(
        outline_replan_requested
        and outline_refinement_count_at_entry >= outline_refinement_max_at_entry
    )
    outline_replan_completed = False

    if mode == "initialize":
        system_prompt = load_prompt("planner.txt", language=language)
        initial_outline_tavily_used = max(
            0,
            int((state.get("retrieval_usage_summary", {}) or {}).get("outline_tavily_call_count", 0) or 0),
        )
        initial_outline_tavily_budget = max(0, int(runtime.config.max_tavily_calls_outline))
        initial_outline_tavily_remaining = max(0, initial_outline_tavily_budget - initial_outline_tavily_used)
        initial_outline_refinement_completed = max(0, int(state.get("outline_iteration_count", 0) or 0))
        initial_outline_refinement_max = max(
            0,
            int(state.get("max_outline_refinement_rounds", DEFAULT_MAX_OUTLINE_REFINEMENT_ROUNDS) or 0),
        )
        initial_outline_refinement_remaining = max(
            0, initial_outline_refinement_max - initial_outline_refinement_completed
        )
        if language == "en":
            compact_text = (
                " Compact-outline is enabled: use only necessary sections and leaves; a leaf may hold atomic Questions sharing principal sources, paths, and prose structure."
                if compact_outline else ""
            )
            limit_text = (
                f" The number of top-level sections must not exceed {requested_section_limit}; this is a hard constraint."
                if requested_section_limit else ""
            )
            user_prompt = (
                f"Original user query (highest priority; Background normalization must not replace, delete, or weaken it):\n{state['user_query']}\n\n"
                f"Unified research time reference: {research_current_date} ({research_current_year}). Plan current/latest/recent requirements against this reference. Do not assume an old year is latest before verification. Distinguish release or edition year, underlying data year or period, and effective date. Treat publication lag as an Evidence limitation rather than moving the task to an earlier year.\n\n"
                f"Outline-stage Tavily budget: total {initial_outline_tavily_budget}; used {initial_outline_tavily_used}; remaining {initial_outline_tavily_remaining}. Use it for tradeoffs; code does not decide Next Action.\n"
                f"Outline research-update rounds: maximum {initial_outline_refinement_max}; completed {initial_outline_refinement_completed}; remaining {initial_outline_refinement_remaining}. A round begins only when outline_global Retriever executes at least one query and includes Planner absorption, Analyst review, and any necessary final Planner revision. Initial and intermediate versions do not count separately. Rounds are constraints, not targets.\n\n"
                f"Background normalized query (supplementary only; original query prevails):\n{state['normalized_query']}\n\n"
                f"Background notes:\n{state['background_notes']}\n\nBackground keywords: {', '.join(state['background_keywords']) or 'none'}\n\n"
                "Build a concise research plan and strict two-level executable outline. Choose counts according to the task. Before output, check whether any leaf Question combines independent deliverables, lacks a retrieval boundary, or needs unrelated materials. Split compound Questions inside a leaf first; split leaves only when principal sources, paths, and prose structures are materially different."
                f"{ATOMIC_OUTLINE_CONTRACT_EN}{DYNAMIC_OUTLINE_CONTRACT_EN}{compact_text}{limit_text}"
            )
        else:
            user_prompt = (
            f"原始用户问题（最高优先级，不得被背景规范化结果替代、删减或弱化）：\n{state['user_query']}\n\n"
            f"本次研究的统一时间基准：{research_current_date}（{research_current_year}年）。对于‘目前’、‘当前’、‘最新’、‘最近几年’等相对时间表达，必须以这个时间基准规划研究；不要在未核验时预设某个年份就是最新。涉及年度榜单、报告、统计、评级、法规或数据库版本时，应区分发布/版次年份、底层数据年度或统计期和生效日期；如果最新公开资料存在发布时滞，应把时滞作为证据限制，而不是擅自把任务改成较早年份。\n\n"
            f"大纲阶段 Tavily 检索预算：总计 {initial_outline_tavily_budget} 次；已使用 {initial_outline_tavily_used} 次；剩余 {initial_outline_tavily_remaining} 次。预算用于规划检索取舍，不由代码替你决定 Next Action。\n"
            f"大纲研究更新轮次：上限 {initial_outline_refinement_max} 轮；已完成 {initial_outline_refinement_completed} 轮；剩余 {initial_outline_refinement_remaining} 轮。一次轮次只在 outline_global Retriever 实际执行至少 1 个 query 后开始，并经过 Planner 吸收证据、Analyst 评审以及必要的 Planner 最终修订后结算；初始大纲和中间 Planner 版本不单独计数。轮次是现实资源约束，不是需要用满的目标，也不会由代码替你决定 Next Action。\n\n"
            f"Background 规范化问题（仅作补充理解和消歧，若与原始问题冲突，以原始问题为准）：\n{state['normalized_query']}\n\n"
            f"背景笔记：\n{state['background_notes']}\n\n"
            f"背景关键词：{', '.join(state['background_keywords']) or 'none'}\n\n"
            "请构建简洁研究计划和两级可执行大纲。请按任务实际需要决定章节、执行节点和问题数量，"
            f"{ATOMIC_OUTLINE_CONTRACT}"
            f"{DYNAMIC_OUTLINE_CONTRACT}"
            "输出前逐项检查：如果某个叶子问题仍包含多个独立交付目标、检索边界不清，或需要大量互不相干的资料才能回答，"
            "必须先在原节点内拆成多个原子 Question；只有拆分后不再共享主要来源、检索路径和正文结构时，再拆成多个叶子节点。"
            f"{compact_outline_instruction}"
            f"{section_limit_instruction}"
            )
        try:
            plan_text, empty_output_retried, planner_finish_reason = _complete_planner_with_empty_retry(
                runtime,
                system_prompt,
                user_prompt,
                language=language,
            )
            if planner_finish_reason:
                extra["planner_finish_reason"] = planner_finish_reason
            if empty_output_retried:
                extra["planner_empty_output_retry"] = "completed" if plan_text.strip() else "failed"
            # Temporary diagnostic: preserve the model's untouched first Planner
            # response so schema failures can be distinguished from empty output.
            extra["planner_raw_output_before_schema_validation"] = plan_text
            if planner_finish_reason == "length":
                status = "blocked"
                extra["planner_generation_failed"] = "output_truncated_by_length"
                plan_text = ""
                raise StopIteration
            if not plan_text.strip():
                status = "blocked"
                extra["planner_generation_failed"] = "empty_after_full_regeneration"
                raise StopIteration
            normalized_plan_text, normalization_actions = _normalize_planner_output(plan_text)
            if normalization_actions:
                extra["planner_normalization_actions"] = " | ".join(normalization_actions)
            if normalized_plan_text != plan_text.strip():
                extra["planner_normalized_output"] = normalized_plan_text
            plan_text = normalized_plan_text
            plan_text, schema_errors, remaining_schema_errors, repair_error = _ensure_planner_schema(
                runtime,
                system_prompt,
                plan_text,
                language=language,
            )
            schema_warnings = _planner_schema_warnings(plan_text)
            if schema_warnings:
                extra["planner_schema_warnings"] = " | ".join(schema_warnings)
            if schema_errors:
                extra["planner_schema_errors"] = " | ".join(schema_errors)
                extra["planner_schema_repair"] = "completed" if not remaining_schema_errors else "failed"
            if repair_error:
                extra["planner_schema_repair_error"] = repair_error
            if remaining_schema_errors:
                status = "blocked"
                extra["planner_generation_failed"] = "schema_repair_failed"
        except StopIteration:
            pass
        except Exception as exc:
            if not runtime.config.offline_fallback:
                raise
            plan_text = str(locals().get("plan_text", "") or "")
            status = "blocked"
            extra["planner_generation_failed"] = "planner_exception"
            extra["reason"] = str(exc)
    elif outline_review_pass_at_entry:
        # Analyst pass is terminal for the dynamic-outline phase. Preserve the
        # reviewed complete outline and close the gate without another Planner
        # model call, so the same outline cannot be re-reviewed and reversed.
        user_prompt = (
            "Analyst outline review returned pass. Preserve the reviewed complete "
            "outline and finalize the outline phase without generating a new version."
        )
        plan_text = _base_outline_text(state.get("research_plan", ""))
        extra["outline_pass_terminal"] = "true"
        extra["outline_replan"] = "skipped_after_analyst_pass"
        if not plan_text:
            status = "blocked"
            extra["planner_generation_failed"] = "missing_reviewed_plan_after_analyst_pass"
    elif outline_replan_blocked_by_limit_at_entry:
        # The configured cap counts completed retrieval-led research cycles, not
        # raw Planner rewrites. Once all cycles are already settled, do not allow
        # a new free-running outline revision loop beyond the research-round cap.
        user_prompt = (
            "Outline research-round limit was already reached before this Planner update. "
            "Preserve the current complete outline; no additional outline research cycle is allowed."
        )
        plan_text = _base_outline_text(state.get("research_plan", ""))
        extra["outline_replan"] = "skipped_at_refinement_limit"
        extra["outline_limit_reached_at_entry"] = "true"
        if not plan_text:
            status = "blocked"
            extra["planner_generation_failed"] = "missing_plan_at_refinement_limit"
    elif outline_replan_requested:
        system_prompt = load_prompt("planner.txt", language=language)
        user_prompt = _build_outline_replan_prompt(state, runtime) + section_limit_instruction
        extra["outline_replan"] = "requested"
        try:
            plan_text, empty_output_retried, planner_finish_reason = _complete_planner_with_empty_retry(
                runtime,
                system_prompt,
                user_prompt,
                language=language,
            )
            if planner_finish_reason:
                extra["planner_finish_reason"] = planner_finish_reason
            if empty_output_retried:
                extra["planner_empty_output_retry"] = "completed" if plan_text.strip() else "failed"
            extra["planner_raw_output_before_schema_validation"] = plan_text
            if planner_finish_reason == "length":
                plan_text = str(state.get("research_plan", "")).split("## Dynamic Outline Status", 1)[0].strip()
                status = "blocked" if not plan_text else "fallback"
                extra["outline_replan"] = "fallback"
                extra["planner_generation_failed"] = "output_truncated_by_length_without_previous_plan" if not plan_text else ""
                extra["planner_schema_fallback"] = "previous_plan_after_length_truncation" if plan_text else ""
                raise StopIteration
            if not plan_text.strip():
                plan_text = str(state.get("research_plan", "")).split("## Dynamic Outline Status", 1)[0].strip()
                status = "blocked" if not plan_text else "fallback"
                extra["outline_replan"] = "fallback"
                extra["planner_generation_failed"] = "empty_replan_without_previous_plan" if not plan_text else ""
                extra["planner_schema_fallback"] = "previous_plan_after_empty_regeneration"
                raise StopIteration
            normalized_plan_text, normalization_actions = _normalize_planner_output(plan_text)
            if normalization_actions:
                extra["planner_normalization_actions"] = " | ".join(normalization_actions)
            if normalized_plan_text != plan_text.strip():
                extra["planner_normalized_output"] = normalized_plan_text
            plan_text = normalized_plan_text
            plan_text, schema_errors, remaining_schema_errors, repair_error = _ensure_planner_schema(
                runtime,
                system_prompt,
                plan_text,
                language=language,
            )
            schema_warnings = _planner_schema_warnings(plan_text)
            if schema_warnings:
                extra["planner_schema_warnings"] = " | ".join(schema_warnings)
            if schema_errors:
                extra["planner_schema_errors"] = " | ".join(schema_errors)
                extra["planner_schema_repair"] = "completed" if not remaining_schema_errors else "failed"
            if repair_error:
                extra["planner_schema_repair_error"] = repair_error
            if remaining_schema_errors:
                plan_text = str(state.get("research_plan", "")).split("## Dynamic Outline Status", 1)[0].strip()
                status = "blocked" if not plan_text else "fallback"
                extra["outline_replan"] = "fallback"
                if not plan_text:
                    extra["planner_generation_failed"] = "schema_repair_failed_without_previous_plan"
                extra["planner_schema_fallback"] = "previous_plan"
            else:
                outline_replan_completed = True
                extra["outline_replan"] = "completed"
        except StopIteration:
            pass
        except Exception as exc:
            if not runtime.config.offline_fallback:
                raise
            plan_text = str(state.get("research_plan", "")).split("## Dynamic Outline Status", 1)[0].strip()
            status = "blocked" if not plan_text else "fallback"
            if not plan_text:
                extra["planner_generation_failed"] = "replan_exception_without_previous_plan"
            extra["outline_replan"] = "fallback"
            extra["reason"] = str(exc)
    else:
        user_prompt = (
            f"Current outline version: v{state['outline_version']}\n"
            f"Current node: {state['current_node_id'] or 'none'}\n"
            f"Locked nodes: {len(state['locked_node_ids'])}\n"
            f"Drafted node ids: {', '.join(sorted(state['draft_sections'])) or 'none'}\n"
            f"Evidence gaps: {', '.join(state['evidence_gaps']) or 'none'}\n"
        )
        plan_text = str(state.get("research_plan", "")).split("## Dynamic Outline Status", 1)[0].strip()
        if not plan_text and not state.get("outline_nodes") and not (state.get("report_blueprint") or {}).get("top_level_sections"):
            status = "blocked"
            extra["planner_generation_failed"] = "missing_existing_plan"
    outline_state = _state_for_complete_outline_replacement(state) if outline_replan_completed else state
    if outline_replan_completed:
        extra["outline_state_replacement"] = "complete"

    locked_node_ids = unique_preserve_order(list(outline_state.get("locked_node_ids", [])))
    blocked_node_ids = unique_preserve_order(list(outline_state.get("blocked_node_ids", [])))
    node_rewrite_counts = {
        node_id: int(count)
        for node_id, count in outline_state.get("node_rewrite_counts", {}).items()
    }
    node_targeted_retrieval_counts = {
        node_id: int(count)
        for node_id, count in outline_state.get("node_targeted_retrieval_counts", {}).items()
    }
    node_baseline_retrieval_counts = {
        node_id: int(count)
        for node_id, count in outline_state.get("node_baseline_retrieval_counts", {}).items()
    }
    node_no_admission_counts = {
        node_id: int(count)
        for node_id, count in outline_state.get("node_no_admission_counts", {}).items()
    }
    max_node_rewrites = max(0, int(state.get("max_node_rewrites", DEFAULT_MAX_NODE_REWRITES)))
    max_node_no_admission_rounds = max(
        0,
        int(state.get("max_node_no_admission_rounds", DEFAULT_MAX_NODE_NO_ADMISSION_ROUNDS)),
    )
    retrieval_usage = dict(state.get("retrieval_usage_summary", {}) or {})
    prewrite_tavily_used = max(0, int(retrieval_usage.get("prewrite_tavily_call_count", 0) or 0))
    postwrite_tavily_used = max(0, int(retrieval_usage.get("postwrite_tavily_call_count", 0) or 0))
    prewrite_tavily_remaining = max(0, int(runtime.config.max_tavily_calls_prewrite) - prewrite_tavily_used)
    postwrite_tavily_remaining = max(0, int(runtime.config.max_tavily_calls_postwrite) - postwrite_tavily_used)
    current_retrieval_mode = _sanitize_retrieval_mode(state.get("current_retrieval_mode"))
    targeted_retrieval_pending = bool(state.get("targeted_retrieval_pending", False))
    outline_ready = bool(state.get("outline_ready", False))
    outline_refinement_status = _sanitize_outline_refinement_status(state.get("outline_refinement_status"))
    outline_iteration_count = max(0, int(state.get("outline_iteration_count", 0)))
    max_outline_refinement_rounds = max(
        0,
        int(state.get("max_outline_refinement_rounds", DEFAULT_MAX_OUTLINE_REFINEMENT_ROUNDS)),
    )
    outline_review_verdict = _sanitize_outline_review_verdict(state.get("outline_review_verdict"))
    outline_review_notes = str(state.get("outline_review_notes", "")).strip()
    outline_review_gaps = unique_preserve_order([str(item).strip() for item in state.get("outline_review_gaps", []) if str(item).strip()])
    outline_review_overlaps = unique_preserve_order(
        [str(item).strip() for item in state.get("outline_review_overlaps", []) if str(item).strip()]
    )
    outline_review_warnings = unique_preserve_order(
        [str(item).strip() for item in state.get("outline_review_warnings", []) if str(item).strip()]
    )
    outline_refinement_focus = unique_preserve_order(
        [str(item).strip() for item in state.get("outline_refinement_focus", []) if str(item).strip()]
    )
    outline_issue_types = unique_preserve_order(
        [str(item).strip() for item in state.get("outline_issue_types", []) if str(item).strip()]
    )
    global_seed_evidence_ids = unique_preserve_order(
        [str(source_id).strip() for source_id in state.get("global_seed_evidence_ids", []) if str(source_id).strip()]
    )
    node_status_overrides: dict[str, str] = {}
    section_contract_overrides: dict[str, dict[str, Any]] = {}
    node_targeted_zero_query_streaks = {
        str(node_id): max(0, int(count))
        for node_id, count in (state.get("node_targeted_zero_query_streaks", {}) or {}).items()
        if str(node_id).strip()
    }
    node_postwrite_recovery_no_new_evidence_streaks = {
        str(node_id): max(0, int(count))
        for node_id, count in (state.get("node_postwrite_recovery_no_new_evidence_streaks", {}) or {}).items()
        if str(node_id).strip()
    }
    keep_outline_review_warning = False
    applied_outline_patches = [
        {
            "node_id": str(item.get("node_id", "")).strip(),
            "old_question": str(item.get("old_question", "")).strip(),
            "new_question": str(item.get("new_question", "")).strip(),
            "reason": str(item.get("reason", "")).strip(),
        }
        for item in state.get("applied_outline_patches", [])
        if isinstance(item, dict)
    ]
    outline_patch_why_not_applied = str(state.get("outline_patch_why_not_applied", "")).strip()
    scope_sync_requested = False
    scope_sync_applied = False
    scope_sync_source_node_id = ""
    scope_sync_update = ""
    scope_sync_applied_node_ids: list[str] = []

    if outline_ready:
        current_node_id_before = state["current_node_id"]
        current_contract_before = state["section_contracts"].get(current_node_id_before or "", {})
        current_postwrite_verdict = _sanitize_postwrite_verdict(current_contract_before.get("postwrite_verdict"))
        current_postwrite_failure_type = _sanitize_postwrite_failure_type(
            current_contract_before.get("postwrite_failure_type")
        )
        if (
            current_node_id_before
            and current_node_id_before in state["draft_sections"]
            and current_node_id_before not in locked_node_ids
            and current_node_id_before not in blocked_node_ids
        ):
            if current_postwrite_verdict == "pass":
                scope_sync_update = _normalize_global_scope_update(current_contract_before.get("global_scope_update"))
                scope_sync_requested = bool(
                    scope_sync_update
                    and not bool(current_contract_before.get("global_scope_update_applied", False))
                )
                scope_sync_source_node_id = current_node_id_before if scope_sync_requested else ""
                locked_node_ids = unique_preserve_order(locked_node_ids + [current_node_id_before])
                current_retrieval_mode = "baseline"
                targeted_retrieval_pending = False
                node_postwrite_recovery_no_new_evidence_streaks[current_node_id_before] = 0
                section_contract_overrides[current_node_id_before] = {
                    "postwrite_failure_type": "none",
                    "critical_quality_issues": [],
                    "recovery_action": "none",
                }
                extra["locked_node"] = current_node_id_before
            elif current_postwrite_verdict in {"fail", "invalid"}:
                current_rewrite_count = node_rewrite_counts.get(current_node_id_before, 0)
                current_targeted_retrieval_count = node_targeted_retrieval_counts.get(current_node_id_before, 0)
                critical_quality_issues = unique_preserve_order(
                    str(item).strip()
                    for item in current_contract_before.get("critical_quality_issues", [])
                    if str(item).strip()
                )
                quality_rewrite_limit = max_node_rewrites + EXTRA_CRITICAL_QUALITY_REWRITES
                rewrite_available = current_rewrite_count < max_node_rewrites
                targeted_zero_query_streak = int(
                    node_targeted_zero_query_streaks.get(current_node_id_before, 0)
                )
                no_new_evidence_streak = int(
                    node_postwrite_recovery_no_new_evidence_streaks.get(current_node_id_before, 0)
                )
                retrieval_available = (
                    postwrite_tavily_remaining > 0
                    and targeted_zero_query_streak < 2
                    and no_new_evidence_streak < 2
                )
                blocked_reason = (
                    str(current_contract_before.get("postwrite_note", "")).strip()
                    or "Current node did not pass postwrite review."
                )
                fallback_review_limit_reached = (
                    current_postwrite_failure_type == "unclear"
                    and "fell back" in blocked_reason.lower()
                    and bool(current_contract_before.get("evidence_limited", False))
                    and current_rewrite_count >= 2
                )
                if critical_quality_issues:
                    extra["critical_quality_issues"] = ",".join(critical_quality_issues)
                    extra["critical_quality_rewrite_limit"] = str(quality_rewrite_limit)
                if fallback_review_limit_reached:
                    # Preserve the existing explicit special-accept path. This is
                    # separate from ordinary postwrite fail recovery.
                    selected_recovery_action = "accept_with_warning"
                else:
                    selected_recovery_action, recovery_raw, recovery_fallback = _decide_postwrite_recovery_with_planner(
                        state=state,
                        runtime=runtime,
                        node_id=current_node_id_before,
                        contract=current_contract_before,
                        rewrite_available=rewrite_available,
                        retrieval_available=retrieval_available,
                        rewrite_count=current_rewrite_count,
                        max_rewrites=max_node_rewrites,
                        postwrite_tavily_remaining=postwrite_tavily_remaining,
                        targeted_zero_query_streak=targeted_zero_query_streak,
                        no_new_evidence_streak=no_new_evidence_streak,
                    )
                    extra["planner_recovery_raw_output"] = recovery_raw
                    if recovery_fallback:
                        extra["planner_recovery_fallback"] = "true"
                    if _last_targeted_retrieval_added_no_evidence(state, current_node_id_before):
                        extra["targeted_retrieval_converged"] = "no_new_evidence_reassessed_by_planner"
                extra["failure_type"] = current_postwrite_failure_type
                extra["recovery_action"] = selected_recovery_action
                if selected_recovery_action == "accept_with_warning":
                    locked_node_ids = unique_preserve_order(locked_node_ids + [current_node_id_before])
                    current_retrieval_mode = "baseline"
                    targeted_retrieval_pending = False
                    node_postwrite_recovery_no_new_evidence_streaks[current_node_id_before] = 0
                    section_contract_overrides[current_node_id_before] = {
                        "postwrite_verdict": "pass",
                        "postwrite_failure_type": "none",
                        "recovery_action": "none",
                        "postwrite_note": (
                            "Postwrite review remained unavailable after repeated rewrites; "
                            "the latest evidence-limited draft was retained with warning. "
                            f"Last review note: {blocked_reason}"
                        ),
                    }
                    extra["locked_node"] = current_node_id_before
                    extra["postwrite_warning_accept"] = current_node_id_before
                    extra["rewrite_attempt"] = f"{current_rewrite_count}/{max_node_rewrites}"
                    extra["warning_accept_reason"] = "postwrite_fallback_rewrite_limit"
                elif selected_recovery_action == "rewrite":
                    next_rewrite_count = current_rewrite_count + 1
                    node_rewrite_counts[current_node_id_before] = next_rewrite_count
                    # A rewrite is a meaningful alternate recovery step, so any
                    # prior zero-query targeted attempts are no longer consecutive.
                    node_targeted_zero_query_streaks[current_node_id_before] = 0
                    # A new Writer draft starts a new postwrite recovery episode.
                    node_postwrite_recovery_no_new_evidence_streaks[current_node_id_before] = 0
                    node_status_overrides[current_node_id_before] = "write_ready"
                    section_contract_overrides[current_node_id_before] = {"recovery_action": "rewrite"}
                    extra["rewrite_node"] = current_node_id_before
                    rewrite_limit = quality_rewrite_limit if critical_quality_issues else max_node_rewrites
                    extra["rewrite_attempt"] = f"{next_rewrite_count}/{rewrite_limit}"
                    extra["rewrite_reason"] = blocked_reason
                elif selected_recovery_action == "targeted_retrieval":
                    next_targeted_retrieval_count = current_targeted_retrieval_count + 1
                    node_targeted_retrieval_counts[current_node_id_before] = next_targeted_retrieval_count
                    current_retrieval_mode = "targeted"
                    targeted_retrieval_pending = True
                    retrieval_brief = _get_contract_brief(current_contract_before)
                    section_contract_overrides[current_node_id_before] = {
                        "section_brief": "",
                        "retrieval_brief": retrieval_brief,
                        "selected_evidence_ids": [],
                        "targeted_rewrite_required": False,
                        "prewrite_completed": False,
                        "prewrite_ready_to_write": False,
                        "prewrite_needs_baseline_retrieval": False,
                        "postwrite_verdict": "pending",
                        "recovery_action": "targeted_retrieval",
                    }
                    extra["targeted_retrieval_node"] = current_node_id_before
                    extra["targeted_retrieval_attempt"] = str(next_targeted_retrieval_count)
                    extra["postwrite_tavily_remaining"] = str(postwrite_tavily_remaining)
                    extra["targeted_retrieval_reason"] = blocked_reason
                else:
                    # blocked is a terminal-but-not-passed section state. Keep the
                    # latest draft, record it separately from locked, and continue
                    # with the next executable node.
                    node_status_overrides[current_node_id_before] = "blocked"
                    blocked_node_ids = unique_preserve_order(blocked_node_ids + [current_node_id_before])
                    current_retrieval_mode = "baseline"
                    targeted_retrieval_pending = False
                    node_postwrite_recovery_no_new_evidence_streaks[current_node_id_before] = 0
                    section_contract_overrides[current_node_id_before] = {"recovery_action": "blocked"}
                    extra["postwrite_blocked"] = current_node_id_before
                    extra["postwrite_verdict"] = current_postwrite_verdict
                    extra["blocked_reason"] = blocked_reason
                    extra["retained_blocked_draft"] = current_node_id_before

    planner_generation_failed = bool(str(extra.get("planner_generation_failed", "")).strip())
    core_questions = (
        [] if planner_generation_failed else _parse_core_questions(plan_text, state["normalized_query"])
    )
    outline_items = (
        [] if planner_generation_failed else _parse_outline_items(plan_text, state["normalized_query"])
    )
    if (mode == "initialize" or outline_replan_completed) and compact_outline and requested_section_limit:
        extra["requested_section_limit"] = requested_section_limit
        extra["generated_section_count"] = len(outline_items)
    retrieval_priorities = (
        [] if planner_generation_failed else _parse_retrieval_priorities(plan_text, state["normalized_query"])
    )
    planner_action = (
        _parse_planner_next_action(plan_text)
        if not planner_generation_failed
        else str(state.get("outline_planner_action", "search"))
    )
    if outline_review_pass_at_entry and not planner_generation_failed:
        planner_action = "finalize"
        extra["outline_planner_action_source"] = "analyst_pass_terminal"
    if planner_action not in VALID_OUTLINE_PLANNER_ACTIONS:
        planner_action = "search"
    extra["outline_planner_action"] = planner_action
    retrieval_update_requires_review = bool(
        outline_replan_completed
        and last_node_name_at_entry == "retriever"
        and str(last_extra_at_entry.get("mode", "")) == "outline_global"
    )
    if retrieval_update_requires_review:
        # Preserve the Planner's model-generated Next Action exactly as parsed, but
        # do not execute search/finalize before the newly updated outline has been
        # independently reviewed. This is workflow routing, not semantic rewriting.
        extra["outline_review_required_after_retrieval_update"] = "true"
        extra["outline_deferred_planner_action"] = planner_action
    if planner_generation_failed:
        # Preserve diagnostics but do not parse invalid Planner text into executable
        # research content. The graph will be marked blocked below.
        resolved_report_blueprint = dict(state.get("report_blueprint", {}) or {})
    elif outline_replan_completed:
        resolved_report_blueprint = _build_initial_report_blueprint(
            state,
            plan_text=plan_text,
            outline_items=outline_items,
            core_questions=core_questions,
            retrieval_priorities=retrieval_priorities,
        )
    else:
        resolved_report_blueprint = _resolve_report_blueprint(
            state,
            plan_text=plan_text,
            outline_items=outline_items,
            core_questions=core_questions,
            retrieval_priorities=retrieval_priorities,
        )
    if scope_sync_requested and not planner_generation_failed:
        # A passed node may expose an evidence-supported global correction that affects
        # later nodes. Planner is the only semantic owner: code only gates, validates,
        # and applies its explicit scope_sync output. No Retriever call is made here.
        (
            synced_plan_text,
            synced_report_blueprint,
            scope_sync_applied_node_ids,
            scope_sync_raw,
            scope_sync_diagnostics,
        ) = _run_scope_sync_with_planner(
            state=state,
            runtime=runtime,
            report_blueprint=resolved_report_blueprint,
            passed_node_id=scope_sync_source_node_id,
            global_scope_update=scope_sync_update,
            locked_node_ids=locked_node_ids,
            blocked_node_ids=blocked_node_ids,
        )
        plan_text = synced_plan_text
        resolved_report_blueprint = synced_report_blueprint
        scope_sync_applied = str(scope_sync_diagnostics.get("status", "")) == "applied"
        if scope_sync_applied:
            current_override = dict(section_contract_overrides.get(scope_sync_source_node_id, {}) or {})
            current_override["global_scope_update"] = scope_sync_update
            current_override["global_scope_update_applied"] = True
            section_contract_overrides[scope_sync_source_node_id] = current_override
            extra["mode"] = "scope_sync"
            extra["scope_sync_reason"] = f"scope_sync_after_{scope_sync_source_node_id}"
            extra["scope_sync_raw_output"] = scope_sync_raw
        extra["scope_sync_status"] = str(scope_sync_diagnostics.get("status", "degraded"))
        extra["scope_sync_source_node"] = scope_sync_source_node_id
        extra["scope_sync_updated_nodes"] = ",".join(scope_sync_applied_node_ids) or "none"
        extra["scope_sync_attempt_count"] = str(scope_sync_diagnostics.get("attempt_count", 0))
        extra["scope_sync_failure_reason"] = str(scope_sync_diagnostics.get("failure_reason", ""))
        extra["scope_sync_attempt_errors"] = json.dumps(
            scope_sync_diagnostics.get("attempt_errors", []), ensure_ascii=False
        )
        extra["scope_sync_original_global_update"] = str(
            scope_sync_diagnostics.get("original_global_scope_update", scope_sync_update)
        )

    # Planner model output is authoritative. Review feedback is fed to Planner during
    # replanning; backend code does not rewrite, add, merge, or redistribute nodes/questions.
    applied_outline_patches = []
    if outline_replan_completed:
        outline_patch_why_not_applied = "Planner produced a complete revised outline; deterministic node-question patching is disabled."
    elif outline_ready:
        outline_patch_why_not_applied = "Outline is ready; deterministic node-question patching is disabled."
    elif outline_review_verdict == "pending":
        outline_patch_why_not_applied = "Outline review is pending; deterministic node-question patching is disabled."
    else:
        outline_patch_why_not_applied = "Review feedback must be resolved by Planner output, not backend node-question rewriting."
    (
        outline_nodes,
        root_node_ids,
        leaf_node_ids,
        current_node_id,
        node_open_questions,
        section_contracts,
        report_blueprint,
        evidence_master_ledger,
    ) = _build_outline_state(
        outline_state,
        report_blueprint=resolved_report_blueprint,
        locked_node_ids=locked_node_ids,
        blocked_node_ids=blocked_node_ids,
        writing_phase_ready=_writing_phase_ready(state),
        node_status_overrides=node_status_overrides,
        node_rewrite_counts=node_rewrite_counts,
        section_contract_overrides=section_contract_overrides,
        language=language,
    )
    planner_node_evidence_map = {
        str(node.get("node_id", "")): list(node.get("bound_evidence_ids", []))
        for node in outline_nodes
        if bool(node.get("is_leaf", True)) and str(node.get("node_id", "")).strip()
    }
    planner_section_evidence_map = {
        str(node.get("node_id", "")): unique_preserve_order(
            source_id
            for child_id in node.get("children_ids", [])
            for source_id in planner_node_evidence_map.get(str(child_id), [])
        )
        for node in outline_nodes
        if not bool(node.get("is_leaf", True)) and str(node.get("node_id", "")).strip()
    }
    outline_state = {
        **outline_state,
        "node_evidence_map": planner_node_evidence_map,
        "outline_evidence_binding_candidates": planner_node_evidence_map,
        "outline_target_evidence_map": planner_section_evidence_map,
    }
    evidence_master_ledger = _build_evidence_master_ledger_state(
        {**outline_state, "node_evidence_map": planner_node_evidence_map},
        section_contracts=section_contracts,
    )

    if (
        outline_ready
        and current_node_id
        and current_node_id not in state["draft_sections"]
        and bool(section_contracts.get(current_node_id, {}).get("prewrite_needs_baseline_retrieval", False))
    ):
        baseline_retrieval_attempts = max(0, int(node_baseline_retrieval_counts.get(current_node_id, 0)))
        no_admission_rounds = max(0, int(node_no_admission_counts.get(current_node_id, 0)))
        blocked_by_prewrite_budget = prewrite_tavily_remaining <= 0
        blocked_by_no_admission_limit = no_admission_rounds >= max_node_no_admission_rounds
        if blocked_by_prewrite_budget or blocked_by_no_admission_limit:
            limited_reason = (
                "Prewrite evidence gate reached the shared prewrite-search budget or no-admission limit after "
                f"{prewrite_tavily_used} Tavily call(s), {baseline_retrieval_attempts} retrieval round(s), and "
                f"{no_admission_rounds} no-admission round(s). "
                "Draft this node in evidence-limited mode instead of skipping it."
            )
            existing_brief = str(section_contracts.get(current_node_id, {}).get("section_brief", "")).strip()
            limited_title = str(section_contracts.get(current_node_id, {}).get("section_title", current_node_id)).strip()
            limited_brief = (
                existing_brief
                or (
                    f"\u672c\u8282\u9700\u8981\u56f4\u7ed5\u2018{limited_title}\u2019\u5b8c\u6210\u7ed3\u6784\u6027\u627f\u63a5\u3002"
                    "\u4ec5\u9648\u8ff0\u73b0\u6709\u516c\u5f00\u8d44\u6599\u53ef\u4ee5\u53ef\u9760\u652f\u6301\u7684\u5185\u5bb9\uff1b"
                    "\u975e\u6838\u5fc3\u4e14\u7f3a\u5c11\u53ef\u9760\u652f\u6301\u7684\u7ec6\u8282\u4e0d\u5c55\u5f00\uff0c"
                    "\u7528\u6237\u6838\u5fc3\u8981\u6c42\u82e5\u5b58\u5728\u8d44\u6599\u5c40\u9650\uff0c\u5219\u4ee5\u7814\u7a76\u5bf9\u8c61\u672c\u8eab\u7684\u516c\u5f00\u4fe1\u606f\u8303\u56f4\u6216\u53ef\u6bd4\u53e3\u5f84\u8fdb\u884c\u81ea\u7136\u9650\u5b9a\uff0c\u4e0d\u5f97\u4f5c\u5f3a\u7ed3\u8bba\u3002"
                )
            )
            node_status_overrides[current_node_id] = "write_ready"
            section_contract_overrides[current_node_id] = {
                "section_brief": limited_brief,
                "prewrite_completed": True,
                "prewrite_ready_to_write": True,
                "prewrite_needs_baseline_retrieval": False,
                "evidence_limited": True,
                "postwrite_verdict": "pending",
                "postwrite_note": "",
                "postwrite_failure_type": "none",
                "recovery_action": "none",
            }
            current_contract = dict(section_contracts.get(current_node_id, {}))
            current_contract.update(section_contract_overrides[current_node_id])
            section_contracts[current_node_id] = current_contract
            for node in outline_nodes:
                if node["node_id"] != current_node_id:
                    continue
                node["status"] = "write_ready"
                node["coverage_score"] = _estimate_coverage(node["status"], node.get("bound_evidence_ids", []), state)
                break
            outline_nodes_by_id = {node["node_id"]: node for node in outline_nodes}
            for root_node_id in root_node_ids:
                root_node = outline_nodes_by_id.get(root_node_id)
                if not root_node:
                    continue
                child_nodes = [
                    outline_nodes_by_id[child_id]
                    for child_id in root_node.get("children_ids", [])
                    if child_id in outline_nodes_by_id
                ]
                if child_nodes:
                    root_node["status"] = _derive_structural_status(child_nodes)
            current_retrieval_mode = "baseline"
            targeted_retrieval_pending = False
            extra["recovery_action"] = "limited_evidence_write"
            extra["failure_type"] = "evidence"
            extra["evidence_limited_node"] = current_node_id
            extra["baseline_retrieval_attempts"] = str(baseline_retrieval_attempts)
            extra["prewrite_tavily_used"] = str(prewrite_tavily_used)
            extra["prewrite_tavily_remaining"] = str(prewrite_tavily_remaining)
            extra["no_admission_rounds"] = str(no_admission_rounds)
            extra["limited_evidence_reason"] = limited_reason

    outline_version = max(1, state["outline_version"])
    if not state["outline_nodes"]:
        outline_version = 1
    elif scope_sync_applied:
        # scope_sync is a semantic state synchronization, not a research round.
        # Track it as a new outline version even when node structure is unchanged.
        outline_version = state["outline_version"] + 1
    elif not _same_outline_structure(state["outline_nodes"], outline_nodes):
        outline_version = state["outline_version"] + 1

    last_node_name, last_extra = _last_run_log(state)
    outline_round_completed_now = bool(
        outline_round_closing_after_analyst
        and (
            outline_review_pass_at_entry
            or (
                outline_replan_completed
                and planner_action in {"search", "finalize"}
            )
        )
    )
    outline_retrieval_round_pending = outline_retrieval_round_pending_at_entry
    outline_retrieval_round_query_count = outline_retrieval_round_query_count_at_entry
    if outline_round_completed_now:
        outline_iteration_count += 1
        outline_retrieval_round_pending = False
        outline_retrieval_round_query_count = 0
        extra["outline_research_round_completed"] = str(outline_iteration_count)
        extra["outline_research_round_query_count"] = str(
            outline_retrieval_round_query_count_at_entry
        )

    if not outline_ready:
        global_seed_evidence_ids = unique_preserve_order(
            global_seed_evidence_ids
            + list((evidence_master_ledger.get("node_allowed_evidence_ids") or {}).get("GLOBAL", []))
        )
        outline_tavily_used = max(
            0,
            int((state.get("retrieval_usage_summary", {}) or {}).get("outline_tavily_call_count", 0) or 0),
        )
        outline_tavily_remaining = max(0, int(runtime.config.max_tavily_calls_outline) - outline_tavily_used)
        extra["outline_tavily_remaining"] = str(outline_tavily_remaining)

        if planner_generation_failed:
            outline_refinement_status = "blocked"
            current_retrieval_mode = "baseline"
            targeted_retrieval_pending = False
            extra["outline_gate"] = "blocked"
            extra["outline_block_reason"] = str(extra.get("planner_generation_failed"))
        elif outline_replan_blocked_by_limit_at_entry:
            outline_refinement_status = "blocked"
            current_retrieval_mode = "baseline"
            targeted_retrieval_pending = False
            extra["outline_gate"] = "blocked"
            extra["outline_block_reason"] = "max_outline_refinement_rounds_reached_before_replan"
        elif retrieval_update_requires_review:
            # Every complete outline version produced from fresh Retriever evidence
            # must be reviewed before any model-suggested search/finalize action is
            # executed. The Planner action is preserved in state/logs as generated.
            outline_ready = False
            outline_refinement_status = "needs_review"
            current_retrieval_mode = "outline_global"
            targeted_retrieval_pending = False
            extra["outline_gate"] = "review_after_retrieval_update"
        elif planner_action == "finalize":
            outline_ready = True
            outline_refinement_status = "ready"
            current_retrieval_mode = "baseline"
            targeted_retrieval_pending = False
            extra["outline_gate"] = "finalize"
        elif outline_replan_completed and outline_iteration_count >= max_outline_refinement_rounds:
            # The last allowed retrieval-led cycle has now been settled.  A new
            # search would start an over-limit cycle, so preserve the model's raw
            # action but route to a final review instead of executing that search.
            outline_refinement_status = "needs_review"
            current_retrieval_mode = "outline_global"
            targeted_retrieval_pending = False
            extra["outline_gate"] = "final_review_at_refinement_limit"
            if planner_action == "search":
                extra["outline_search_unexecutable_at_limit"] = "true"
        elif planner_action == "search":
            if outline_tavily_remaining <= 0:
                outline_refinement_status = "blocked"
                current_retrieval_mode = "baseline"
                targeted_retrieval_pending = False
                extra["outline_gate"] = "blocked"
                extra["outline_block_reason"] = "outline_search_budget_exhausted"
            else:
                outline_refinement_status = "needs_retrieval"
                current_retrieval_mode = "outline_global"
                targeted_retrieval_pending = False
                extra["outline_gate"] = "search"
        else:
            outline_refinement_status = "needs_review"
            current_retrieval_mode = "outline_global"
            targeted_retrieval_pending = False
            extra["outline_gate"] = "review"

        extra["outline_status"] = outline_refinement_status
        extra["outline_round"] = f"{outline_iteration_count}/{max_outline_refinement_rounds}"
        if global_seed_evidence_ids:
            extra["outline_seed_evidence"] = str(len(global_seed_evidence_ids))
    else:
        outline_refinement_status = "ready"
        # Preserve an active postwrite targeted-retrieval recovery until Retriever
        # consumes it and the refreshed evidence has been rechecked/re-written.
        # Resetting the mode here would cancel the recovery before the graph router
        # can send the node to Retriever (pending=True) or back through prewrite
        # after Retriever returns (pending=False).
        if current_retrieval_mode != "targeted":
            current_retrieval_mode = "baseline"
            targeted_retrieval_pending = False

    if (
        outline_ready
        and current_retrieval_mode == "targeted"
        and not targeted_retrieval_pending
        and current_node_id
        and current_node_id in state["draft_sections"]
        and bool(section_contracts.get(current_node_id, {}).get("prewrite_completed", False))
        and bool(section_contracts.get(current_node_id, {}).get("prewrite_ready_to_write", False))
        and not bool(section_contracts.get(current_node_id, {}).get("prewrite_needs_baseline_retrieval", False))
        and str(section_contracts.get(current_node_id, {}).get("section_brief", "")).strip()
        and _sanitize_postwrite_verdict(section_contracts.get(current_node_id, {}).get("postwrite_verdict")) == "pending"
    ):
        for node in outline_nodes:
            if node["node_id"] != current_node_id:
                continue
            node["status"] = "write_ready"
            node["coverage_score"] = _estimate_coverage(node["status"], node["bound_evidence_ids"], state)
            break
        extra["targeted_rewrite_node"] = current_node_id

    research_plan = _render_dynamic_outline_status(
        plan_text,
        outline_version,
        current_node_id,
        outline_nodes,
        report_blueprint,
    )
    if not _base_outline_text(state.get("research_plan", "")):
        outline_history_trigger = "initial_generation"
    elif scope_sync_applied:
        outline_history_trigger = f"scope_sync_after_{scope_sync_source_node_id}"
    elif outline_replan_completed:
        outline_history_trigger = "outline_refinement"
    else:
        outline_history_trigger = "planner_update"
    outline_history = _append_outline_history_snapshot(
        state=state,
        plan_text=plan_text,
        outline_version=outline_version,
        outline_iteration_count=outline_iteration_count,
        outline_nodes=outline_nodes,
        report_blueprint=report_blueprint,
        trigger=outline_history_trigger,
    )
    outline_history_artifacts = _persist_outline_history(runtime, outline_history)
    extra["outline_history_count"] = str(len(outline_history))
    if outline_history_artifacts:
        extra["outline_history_manifest"] = outline_history_artifacts.get("manifest", "")
    node_status = {node["node_id"]: node["status"] for node in outline_nodes}
    if outline_ready and current_node_id:
        extra["next_node"] = current_node_id

    run_logs = state["run_logs"] + [
        build_node_log(
            node_name="planner",
            started_at=started_at,
            input_summary=truncate(user_prompt),
            output_summary=(
                f"outline v{outline_version} | {len(outline_nodes)} node(s) | "
                f"locked={len(locked_node_ids)} | current={current_node_id or 'none'}"
                + (
                    f" | action={extra['recovery_action']}:{extra.get('failure_type', 'none')}"
                    if "recovery_action" in extra
                    else ""
                )
                + (
                    f" | rewrite={extra['rewrite_node']}:{extra['rewrite_attempt']}"
                    if "rewrite_node" in extra
                    else ""
                )
                + (
                    f" | postwrite_blocked={extra['postwrite_blocked']}:{extra['postwrite_verdict']}"
                    if "postwrite_blocked" in extra
                    else ""
                )
                + (
                    f" | targeted_retrieval={extra['targeted_retrieval_node']}:{extra['targeted_retrieval_attempt']}"
                    if "targeted_retrieval_node" in extra
                    else ""
                )
                + (
                    f" | targeted_rewrite={extra['targeted_rewrite_node']}"
                    if "targeted_rewrite_node" in extra
                    else ""
                )
                + (
                    f" | outline={extra['outline_status']}"
                    if "outline_status" in extra
                    else ""
                )
                + (
                    f" | gate={extra['outline_gate']}"
                    if "outline_gate" in extra
                    else ""
                )
            ),
            status=status,
            extra=extra,
        )
    ]
    planner_parts = [
        f"[PLANNER] outline_ready={outline_ready}",
        f"current_node_id={current_node_id or 'None'}",
        f"mode={mode}",
    ]
    for key in ("recovery_action", "locked_node", "targeted_retrieval_node", "rewrite_node"):
        value = str(extra.get(key, "")).strip()
        if value:
            planner_parts.append(f"{key}={value}")
    _verbose_print(runtime, " ".join(planner_parts))
    if str(extra.get("outline_gate", "")) in {"blocked", "ready_with_warnings"}:
        reason = (
            str(extra.get("outline_block_reason", "")).strip()
            or str(extra.get("outline_warning_reason", "")).strip()
            or "none"
        )
        _verbose_print(
            runtime,
            f"[PLANNER] outline_status={outline_refinement_status} review_verdict={outline_review_verdict} current_node_id={current_node_id or 'None'} reason={reason}",
        )
    updates = {
        "research_plan": research_plan.strip(),
        "outline_version": outline_version,
        "outline_history": outline_history,
        "outline_history_artifacts": outline_history_artifacts,
        "outline_nodes": outline_nodes,
        "root_node_ids": root_node_ids,
        "leaf_node_ids": leaf_node_ids,
        "report_blueprint": report_blueprint,
        "outline_refinement_status": outline_refinement_status,
        "outline_planner_action": planner_action,
        "outline_iteration_count": outline_iteration_count,
        "max_outline_refinement_rounds": max_outline_refinement_rounds,
        "outline_retrieval_round_pending": outline_retrieval_round_pending,
        "outline_retrieval_round_query_count": outline_retrieval_round_query_count,
        "compact_outline": compact_outline,
        "outline_review_verdict": outline_review_verdict,
        "outline_review_notes": outline_review_notes,
        "outline_review_gaps": outline_review_gaps,
        "outline_review_overlaps": outline_review_overlaps,
        "outline_review_warnings": outline_review_warnings,
        "outline_refinement_focus": outline_refinement_focus,
        "outline_issue_types": outline_issue_types,
        "outline_review_raw": state.get("outline_review_raw", ""),
        "outline_last_new_evidence_ids": [] if outline_replan_completed else state.get("outline_last_new_evidence_ids", []),
        "outline_ready": outline_ready,
        "global_seed_evidence_ids": global_seed_evidence_ids,
        "outline_target_attempt_counts": outline_state.get("outline_target_attempt_counts", {}),
        "outline_target_evidence_map": outline_state.get("outline_target_evidence_map", {}),
        "outline_evidence_binding_candidates": outline_state.get("outline_evidence_binding_candidates", {}),
        "node_evidence_map": outline_state.get("node_evidence_map", {}),
        "current_node_id": current_node_id,
        "node_status": node_status,
        "node_rewrite_counts": node_rewrite_counts,
        "node_targeted_retrieval_counts": node_targeted_retrieval_counts,
        "node_targeted_zero_query_streaks": node_targeted_zero_query_streaks,
        "node_postwrite_recovery_no_new_evidence_streaks": node_postwrite_recovery_no_new_evidence_streaks,
        "node_baseline_retrieval_counts": node_baseline_retrieval_counts,
        "node_no_admission_counts": node_no_admission_counts,
        "node_retrieval_memory": outline_state.get("node_retrieval_memory", {}),
        "locked_node_ids": locked_node_ids,
        "blocked_node_ids": blocked_node_ids,
        "section_contracts": section_contracts,
        "node_review_notes": outline_state.get("node_review_notes", {}),
        "node_open_questions": node_open_questions,
        "evidence_master_ledger": evidence_master_ledger,
        "node_used_evidence_ids": outline_state.get("node_used_evidence_ids", {}),
        "node_citation_trace": outline_state.get("node_citation_trace", {}),
        "citation_validation_errors": outline_state.get("citation_validation_errors", []),
        "draft_sections": outline_state.get("draft_sections", {}),
        "applied_outline_patches": applied_outline_patches,
        "outline_patch_why_not_applied": outline_patch_why_not_applied,
        "current_retrieval_mode": current_retrieval_mode,
        "targeted_retrieval_pending": targeted_retrieval_pending,
        "run_logs": run_logs,
    }
    persist_incremental_state(runtime.run_dir, {**state, **updates})
    return updates


