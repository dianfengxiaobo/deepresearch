from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from app.models.evidence import EvidenceRegistry
from app.tools.citations import CitationManager
from app.utils.logging import build_node_log, truncate
from app.utils.outline_retrieval_history import format_outline_query_history
from app.utils.text import (
    extract_list_items,
    format_evidence_cards,
    load_prompt,
    split_markdown_sections,
    tokenize,
    unique_preserve_order,
)
from app.utils.language import state_output_language

if TYPE_CHECKING:
    from app.graph.builder import GraphRuntime
    from app.graph.state import ReportState, SectionContract


def _verbose_print(runtime: "GraphRuntime", message: str) -> None:
    if runtime.config.verbose_console:
        print(message, flush=True)


VALID_POSTWRITE_FAILURE_TYPES = {"none", "writing", "evidence", "mixed", "unresolved", "unclear"}
VALID_OUTLINE_REVIEW_VERDICTS = {"pending", "pass", "revise", "fail"}
REQUIRED_POSTWRITE_SECTION_TITLES = ("Postwrite Verdict", "Review Findings", "Recovery Type", "Postwrite Note", "Global Scope Update")


POSTWRITE_AUDIT_STYLE_TERMS: tuple[tuple[str, str], ...] = (
    ("本节点", "internal node language"),
    ("当前节点", "internal node language"),
    ("Evidence Registry", "internal evidence registry language"),
    ("evidence registry", "internal evidence registry language"),
    ("Evidence Card", "internal evidence-card language"),
    ("evidence card", "internal evidence-card language"),
    ("Evidence ID", "internal evidence-id language"),
    ("evidence id", "internal evidence-id language"),
    ("证据卡", "internal evidence-card language"),
    ("当前证据库", "internal evidence-registry language"),
    ("绑定 Evidence", "internal evidence-binding language"),
    ("绑定 evidence", "internal evidence-binding language"),
    ("允许使用的 Evidence", "internal evidence-permission language"),
    ("允许使用的 evidence", "internal evidence-permission language"),
    ("Retriever", "internal retriever language"),
    ("retriever", "internal retriever language"),
    ("本次检索", "internal retrieval-process language"),
    ("检索未找到", "internal retrieval-process language"),
    ("搜索预算", "internal retrieval-budget language"),
    ("检索预算", "internal retrieval-budget language"),
    ("系统无法获取", "internal system-state language"),
    ("当前 Evidence", "internal evidence-state language"),
    ("当前 evidence", "internal evidence-state language"),
    ("原文如此", "internal evidence-card/process language"),
)

POSTWRITE_AUDIT_STYLE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?m)^\s*#{1,6}\s+\S"), "markdown heading inside section body"),
    (
        re.compile(
            "\u57fa\u4e8e\s*\[(?:S)?\d+\]"
            "(?:\s*[\u4e0e\u548c\u3001,\uff0c]\s*\[(?:S)?\d+\])*"
            "\s*(?:\u4e24\u4efd|\u591a\u4efd)?\u8bc1\u636e"
        ),
        "audit-style numbered-evidence lead-in",
    ),
    (
        re.compile(
            "(?:^|[\u3002\uff1b;]\s*)\[(?:S)?\d+\]\s*"
            "(?:\u62a5\u544a|\u663e\u793a|\u6307\u51fa|\u8ba4\u4e3a|\u7814\u7a76|\u660e\u786e)"
        ),
        "citation marker used as sentence subject",
    ),
    (
        re.compile(
            "(?:\u7cfb\u7edf\u7efc\u8ff0|\u7814\u7a76|\u6587\u732e|\u8bc1\u636e)"
            "\s*\[(?:S)?\d+\]\s*"
            "(?:\u663e\u793a|\u6307\u51fa|\u62a5\u544a|\u8ba4\u4e3a|\u660e\u786e)"
        ),
        "citation marker embedded in subject phrase",
    ),
    (re.compile("\u672c\u8282\u5c06\s*\[(?:S)?\d+\]"), "process phrase treats evidence as section object"),
    (re.compile(r"\baddresses\b", re.IGNORECASE), "internal prompt leakage"),
    (re.compile(r"the strongest supporting evidence", re.IGNORECASE), "internal prompt leakage"),
    (re.compile(r"section brief|evidence cards?|must answer questions?", re.IGNORECASE), "internal prompt leakage"),
)


def _postwrite_audit_style_findings(draft_section: str) -> list[str]:
    findings: list[str] = []
    for term, message in POSTWRITE_AUDIT_STYLE_TERMS:
        if term in draft_section:
            findings.append(message)
    for pattern, message in POSTWRITE_AUDIT_STYLE_PATTERNS:
        if pattern.search(draft_section):
            findings.append(message)
    return unique_preserve_order(findings)


def _draft_looks_truncated(draft_section: str) -> bool:
    cleaned = str(draft_section or "").strip()
    if not cleaned:
        return True
    cleaned = re.sub(r"(?:\s*\[(?:S\d+)(?:\s*,\s*S\d+)*\])+$", "", cleaned).rstrip()
    if not cleaned:
        return True
    # Short evidence-limited paragraphs may legitimately omit terminal punctuation.
    # Treat a missing sentence ending as truncation only for substantial drafts.
    if len(cleaned) < 200:
        return False
    return cleaned[-1] not in "。！？!?；;：:.）)]】”’\"'"


def _normalize_critical_quality_issues(
    raw_value: str,
    *,
    review_findings: str,
    postwrite_note: str,
    style_findings: list[str],
    draft_section: str,
) -> list[str]:
    # The model owns the semantic judgment. Code only parses the explicit
    # Critical Quality Issues field plus deterministic checks on the draft
    # itself. Do not infer a failure from free-form review text such as
    # "无提示词泄露", which previously caused reverse false positives.
    del review_findings, postwrite_note
    raw = str(raw_value or "").casefold()
    issues: list[str] = []
    if any(term in raw for term in ("截断", "truncated", "cut off")):
        issues.append("truncated")
    if _draft_looks_truncated(draft_section):
        issues.append("truncated")
    if style_findings or any(
        term in raw
        for term in ("提示词泄露", "内部提示", "prompt leakage", "internal prompt")
    ):
        issues.append("prompt_leakage")
    return unique_preserve_order(issues)


def _postwrite_output_contract_findings(
    *,
    current_node: dict,
    section_contract: dict,
    draft_section: str,
) -> list[str]:
    del current_node, section_contract
    findings: list[str] = []
    citation_findings = CitationManager().find_malformed_citation_markers(draft_section)
    findings.extend(f"citation format violation: {finding}" for finding in citation_findings)
    return unique_preserve_order(findings)

NEGATED_REVIEW_CUES = (
    "none blocking",
    "none noted",
    "none identified",
    "none observed",
    "no blocking",
    "not blocking",
    "not a blocker",
    "no blocker",
    "no blockers",
    "no issue",
    "no issues",
    "no structural issue",
    "no structure issue",
)

UNRESOLVED_FALLBACK_CUES = (
    "out of scope",
    "needs replanning",
    "need replanning",
    "requires replanning",
    "require replanning",
    "needs replan",
    "requires replan",
    "cannot be resolved within current node",
    "can't be resolved within current node",
    "cannot recover within current node",
    "can't recover within current node",
    "not recoverable within current node",
    "cannot support recovery choice",
    "can't support recovery choice",
    "no safe recovery choice",
    "unrecoverable",
)

CONSERVATIVE_UNCLEAR_CUES = (
    "invalid review output",
    "review output omitted",
    "omitted the required verdict section",
    "did not provide a valid verdict",
    "incomplete output",
    "malformed output",
)

EVIDENCE_FALLBACK_CUES = (
    "unsupported claim",
    "unsupported claims",
    "overreach",
    "overreaches",
    "missing evidence",
    "needs direct support",
    "needs more support",
    "support gap",
    "citation gap",
    "citation support",
    "not supported",
    "lacks support",
    "more evidence",
    "corroborat",
    "direct supporting evidence",
)

WRITING_FALLBACK_CUES = (
    "structure issue",
    "structure issues",
    "does not fully follow the section brief",
    "does not follow the section brief",
    "doesn't follow the section brief",
    "rewrite this node",
    "rewrite the node",
    "rewrite this section",
    "rewrite the section",
    "rework the draft",
    "rework this node",
    "rework this section",
    "clarity",
    "organization",
    "flow",
    "scope drift",
    "scope issue",
    "too broad",
    "too narrow",
)

PREWRITE_READY_CUES = (
    "ready",
    "sufficient",
    "enough evidence",
    "write now",
    "can draft",
    "proceed to drafting",
)

PREWRITE_NEEDS_EVIDENCE_CUES = (
    "needs evidence",
    "insufficient",
    "not enough evidence",
    "missing evidence",
    "requires retrieval",
    "needs retrieval",
    "needs more support",
    "needs baseline retrieval",
)


def _get_current_node(state: "ReportState") -> dict:
    current_node_id = state["current_node_id"]
    if not current_node_id:
        raise ValueError("analyst requires current_node_id for node-scoped prewrite analysis.")
    for node in state["outline_nodes"]:
        if node["node_id"] == current_node_id:
            return node
    raise ValueError(f"analyst could not find outline node '{current_node_id}'.")


def _fallback_prewrite(current_node: dict, evidence_cards: list[dict], language: str = "zh") -> str:
    source_ids = [
        str(card.get("source_id", "")).strip()
        for card in evidence_cards[:2]
        if str(card.get("source_id", "")).strip()
    ]
    source_text = f"[{','.join(source_ids)}]" if source_ids else "none"
    questions = [
        str(item).strip()
        for item in current_node.get("open_questions", [])[:3]
        if str(item).strip()
    ] or [str(current_node.get("goal", "")).strip() or str(current_node.get("title", "")).strip()]
    if language == "en":
        coverage_lines = "\n".join(
            f"- {question} | missing | none | Automated prewrite checking failed and cannot reliably confirm whether current evidence directly covers this question."
            for question in questions
        )
        retrieval_lines = "\n".join(f"- Find material that directly answers: {question}" for question in questions)
        return (
            "## Write Readiness\nneeds_evidence\n\n## Coverage Check\n"
            f"{coverage_lines}\n\n## Section Brief\nThis section examines {str(current_node.get('goal', '')).strip() or str(current_node.get('title', '')).strip()}; until question coverage is reconfirmed, do not extend facts or conclusions beyond the currently authorized sources {source_text}.\n\n"
            "## Evidence Boundaries\n- Do not add data, comparison results, or causal conclusions not explicit in the evidence.\n- Narrow claims where evidence provides only partial support.\n\n"
            f"## Retrieval Targets\n{retrieval_lines}"
        )
    coverage_lines = "\n".join(
        f"- {question} | missing | none | 自动写前检查失败，无法可靠确认现有证据是否直接覆盖该问题。"
        for question in questions
    )
    retrieval_lines = "\n".join(f"- 查找能够直接回答：{question}" for question in questions)
    return (
        "## Write Readiness\n"
        "needs_evidence\n\n"
        "## Coverage Check\n"
        f"{coverage_lines}\n\n"
        "## Section Brief\n"
        f"本节围绕{str(current_node.get('goal', '')).strip() or str(current_node.get('title', '')).strip()}展开；"
        f"在重新确认问题覆盖前，不扩展超出当前允许来源 {source_text} 的事实或结论。\n\n"
        "## Evidence Boundaries\n"
        "- 不补写证据中未明确提供的数据、比较结果或因果结论。\n"
        "- 对证据只能部分支持的内容缩小表述范围。\n\n"
        "## Retrieval Targets\n"
        f"{retrieval_lines}"
    )


def _fallback_postwrite(
    current_node: dict,
    *,
    section_brief: str,
    draft_section: str,
    evidence_cards: list[dict],
    language: str = "zh",
) -> str:
    evidence_note = "none"
    if evidence_cards:
        evidence_note = ", ".join(card["source_id"] for card in evidence_cards[:2])
    structure_note = "Automated postwrite review fell back and cannot validate the current structure with confidence."
    if len(draft_section.split()) < 40:
        structure_note = "Automated postwrite review fell back, and the current draft is also thin for this node."
    return (
        "## Postwrite Verdict\n"
        "fail\n\n"
        "## Review Findings\n"
        "- Unsupported claims: automated postwrite fallback could not verify the draft against the allowed evidence.\n"
        f"- Missing evidence: automated postwrite fallback cannot confirm support beyond the currently allowed evidence [{evidence_note}].\n"
        f"- Structure issues: {structure_note}\n\n"
        "## Recovery Type\n"
        "unclear\n\n"
        "## Postwrite Note\n"
        f"Postwrite review fell back for node '{current_node['title']}'. Keep the section blocked until the draft is reworked within the current evidence scope and re-reviewed against the brief '{section_brief}'.\n\n"
        "## Global Scope Update\n"
        "none"
    )


def _get_section_contract(state: "ReportState", current_node: dict) -> "SectionContract":
    node_id = current_node["node_id"]
    return state["section_contracts"].get(
        node_id,
        {
            "node_id": node_id,
            "section_title": current_node["title"],
            "section_goal": current_node["goal"],
            "evidence_scope": str(current_node.get("evidence_scope", "local")).strip().lower() if str(current_node.get("evidence_scope", "local")).strip().lower() in {"local", "global"} else "local",
            "must_answer_questions": current_node.get("open_questions", []),
            "allowed_evidence_ids": [],
            "selected_evidence_ids": [],
            "last_written_selected_evidence_ids": [],
            "targeted_rewrite_required": False,
            "section_brief": "",
            "retrieval_brief": "",
            "prewrite_completed": False,
            "prewrite_ready_to_write": False,
            "prewrite_needs_baseline_retrieval": False,
            "evidence_limited": False,
            "missing_inline_citations": False,
            "critical_quality_issues": [],
            "postwrite_verdict": "pending",
            "postwrite_note": "",
            "postwrite_failure_type": "none",
            "recovery_action": "none",
            "global_scope_update": "",
            "global_scope_update_applied": False,
        },
    )


def _sanitize_evidence_scope(value: object) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in {"local", "global"} else "local"


def _resolve_allowed_evidence_ids(state: "ReportState", node_id: str, section_contract: dict) -> list[str]:
    scope = _sanitize_evidence_scope(section_contract.get("evidence_scope"))
    if scope == "global":
        return unique_preserve_order(
            str(entry.get("source_id", "")).strip().upper()
            for entry in state.get("evidence_registry", [])
            if str(entry.get("source_id", "")).strip()
        )
    return unique_preserve_order(
        str(source_id).strip().upper()
        for source_id in (section_contract.get("allowed_evidence_ids") or state.get("node_evidence_map", {}).get(node_id, []))
        if str(source_id).strip()
    )


def _normalize_global_scope_update(value: object) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    if normalized in {"none", "无", "无。", "n/a", "na", "no update", "not applicable"}:
        return ""
    return text


def _resolve_mode(state: "ReportState") -> str:
    if not bool(state.get("outline_ready", False)):
        return "outline_review"
    node_id = state["current_node_id"]
    if not node_id:
        raise ValueError("analyst requires current_node_id once outline refinement is ready.")
    section_contract = state["section_contracts"].get(node_id, {})
    has_brief = bool(str(section_contract.get("section_brief", "")).strip())
    has_draft = bool(str(state["draft_sections"].get(node_id, "")).strip())
    return "postwrite" if has_draft and has_brief else "prewrite"


def _normalize_postwrite_verdict(text: str) -> str:
    first_line = text.strip().splitlines()[0].strip() if text.strip() else ""
    normalized = re.sub(r"[^a-z]", "", first_line.lower())
    if normalized == "fail":
        return "fail"
    if normalized == "pass":
        return "pass"
    return "invalid"


def _normalize_postwrite_failure_type(text: str) -> str:
    lowered = text.strip().lower()
    if not lowered:
        return "unclear"
    normalized = re.sub(r"[^a-z]+", "", lowered)
    alias_map = {
        "none": {"none", "pass", "supported", "ready"},
        "writing": {"writing", "structure", "structural", "rewrite", "organization", "clarity"},
        "evidence": {"evidence", "support", "unsupported", "citation", "retrieval"},
        "mixed": {"mixed", "both"},
        "unresolved": {"unresolved", "blocked", "unrecoverable", "replan", "replanning"},
        "unclear": {"unclear", "unknown", "ambiguous", "invalid"},
    }
    for failure_type, aliases in alias_map.items():
        if normalized in aliases:
            return failure_type
    if any(keyword in lowered for keyword in ("unsupported", "missing evidence", "support gap", "citation", "source support")):
        return "evidence"
    if any(keyword in lowered for keyword in ("structure", "organization", "clarity", "rewrite", "scope", "flow")):
        return "writing"
    if any(keyword in lowered for keyword in ("unrecoverable", "unresolved", "blocked", "needs replanning")):
        return "unresolved"
    return "unclear"


def _missing_postwrite_sections(sections: dict[str, str]) -> list[str]:
    missing: list[str] = []
    for title in REQUIRED_POSTWRITE_SECTION_TITLES:
        if not str(sections.get(title, "")).strip():
            missing.append(title)
    return missing


def _normalize_outline_review_verdict(text: str) -> str:
    normalized = re.sub(r"[^a-z]", "", text.strip().lower())
    if normalized in {"pass", "revise", "fail"}:
        return normalized
    return "revise"


def _parse_outline_review_items(text: str) -> list[str]:
    empty_markers = {"none", "n/a", "na", "no gaps", "no overlaps", "no priorities"}
    def _is_empty_marker(item: str) -> bool:
        normalized = re.sub(r"[.\s]+$", "", item.strip().lower())
        if normalized in empty_markers:
            return True
        return any(
            normalized.startswith(f"{marker} ") or normalized.startswith(f"{marker}(")
            for marker in empty_markers
        )

    return unique_preserve_order(
        [
            item
            for item in extract_list_items(text)
            if not _is_empty_marker(item)
        ]
    )


def _normalize_prewrite_verdict(text: str) -> str:
    normalized = re.sub(r"[^a-z_]+", "", text.strip().lower())
    if normalized in {"ready", "writeready", "write_ready", "pass", "sufficient"}:
        return "ready"
    if normalized in {"needsevidence", "needs_evidence", "insufficient", "retrieval", "baseline", "evidence"}:
        return "needs_evidence"
    return "unknown"


def _parse_prewrite_coverage_rows(text: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in extract_list_items(text):
        parts = [part.strip() for part in item.split("|")]
        if len(parts) < 3:
            continue
        status = re.sub(r"[^a-z]", "", parts[1].lower())
        if status not in {"covered", "partial", "missing"}:
            continue
        evidence_ids = unique_preserve_order(
            re.findall(r"\bS\d+\b", parts[2], flags=re.IGNORECASE)
        )
        rows.append(
            {
                "question": parts[0].strip(" -"),
                "status": status,
                "evidence_ids": [source_id.upper() for source_id in evidence_ids],
            }
        )
    return rows


def _parse_prewrite_selected_evidence_ids(
    selected_text: str,
    *,
    coverage_check: str,
    section_brief: str,
    candidate_evidence_ids: list[str],
) -> list[str]:
    """Return the Analyst-selected writing evidence as a valid candidate subset."""
    explicit_ids = unique_preserve_order(
        [source_id.upper() for source_id in re.findall(r"\bS\d+\b", selected_text, flags=re.IGNORECASE)]
    )
    coverage_ids: list[str] = []
    for row in _parse_prewrite_coverage_rows(coverage_check):
        if row["status"] in {"covered", "partial"}:
            coverage_ids.extend(str(source_id).upper() for source_id in row["evidence_ids"])
    coverage_ids = unique_preserve_order(coverage_ids)
    candidate_set = {str(source_id).strip().upper() for source_id in candidate_evidence_ids if str(source_id).strip()}
    coverage_set = set(coverage_ids)
    brief_ids = unique_preserve_order(
        [source_id.upper() for source_id in re.findall(r"\bS\d+\b", section_brief, flags=re.IGNORECASE)]
    )
    valid_explicit_ids = [
        source_id
        for source_id in explicit_ids
        if source_id in candidate_set and source_id in coverage_set
    ]
    valid_brief_ids = [
        source_id
        for source_id in brief_ids
        if source_id in candidate_set and source_id in coverage_set
    ]
    return unique_preserve_order(
        valid_explicit_ids
        + [source_id for source_id in coverage_ids if source_id in candidate_set]
        + valid_brief_ids
    )


_INLINE_SOURCE_CITATION_PATTERN = re.compile(
    r"\[(?:S\d+)(?:\s*[,，]\s*S\d+)*\]",
    flags=re.IGNORECASE,
)
_BRIEF_PLANNING_PREFIX_PATTERN = re.compile(
    r"^(?:(?:正文|本节|写作|论述|先|再|随后|最后|应|需要|可|建议|围绕|按照|将|拟)"
    r"|(?:比较(?!结果)|分析(?!显示|表明)|说明|讨论|介绍|概述|核对|梳理|重点(?:考察|说明|分析)))",
)
_BRIEF_DATE_OR_NUMBER_PATTERN = re.compile(
    r"(?:\b(?:19|20)\d{2}\s*年|\b(?:19|20)\d{2}[-/.]\d{1,2}(?:[-/.]\d{1,2})?\b|"
    r"(?:[$€£¥￥]\s*)?\d+(?:[.,]\d+)?\s*(?:%|％|亿元|万亿元|亿美元|百万|万|倍|家|项|次|年|月|日|季度))",
    flags=re.IGNORECASE,
)
_BRIEF_RATING_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:AAA|AA[+-]?|A[+-]?|BBB[+-]?|BB[+-]?|B[+-]?|CCC[+-]?|CC|Aaa|Aa[1-3]|A[1-3]|Baa[1-3]|Ba[1-3]|B[1-3]|Caa[1-3]|Ca|C)(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_BRIEF_ENTITY_EVENT_PATTERN = re.compile(
    r"(?:[A-Z][A-Za-z0-9&.'’+-]*(?:\s+[A-Z][A-Za-z0-9&.'’+-]*)*|[\u4e00-\u9fff]{2,}(?:公司|集团|保险|银行|机构|委员会|监管局))"
    r".{0,28}?(?:完成|宣布|发布|发行|收购|合并|设立|获批|进入|退出|增资|融资|分红|派息|上调|下调|维持|确认|获得|实现|达到|位列|排名|位于|成立于|隶属于|拥有|持有|覆盖|属于|是)",
)


def _normalize_brief_source_citations(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        ids = unique_preserve_order(
            source_id.upper()
            for source_id in re.findall(r"S\d+", match.group(0), flags=re.IGNORECASE)
        )
        return "[" + ",".join(ids) + "]" if ids else ""

    return _INLINE_SOURCE_CITATION_PATTERN.sub(_replace, str(text or ""))


def _brief_statement_units(section_brief: str) -> list[str]:
    units: list[str] = []
    for line in str(section_brief or "").splitlines():
        cleaned = re.sub(r"^\s*[-*+]\s+", "", line).strip()
        if not cleaned:
            continue
        units.extend(
            part.strip()
            for part in re.split(r"(?<=[。！？!?；;])\s*", cleaned)
            if part.strip()
        )
    return units


def _brief_unit_contains_concrete_fact(unit: str) -> bool:
    without_citations = _INLINE_SOURCE_CITATION_PATTERN.sub("", str(unit or "")).strip()
    if not without_citations:
        return False
    if _BRIEF_PLANNING_PREFIX_PATTERN.search(without_citations):
        return False
    return bool(
        _BRIEF_DATE_OR_NUMBER_PATTERN.search(without_citations)
        or _BRIEF_RATING_PATTERN.search(without_citations)
        or _BRIEF_ENTITY_EVENT_PATTERN.search(without_citations)
    )


def _section_brief_fact_citation_issues(
    section_brief: str,
    *,
    selected_evidence_ids: list[str],
) -> list[str]:
    selected_set = {
        str(source_id).strip().upper()
        for source_id in selected_evidence_ids
        if str(source_id).strip()
    }
    issues: list[str] = []
    for index, unit in enumerate(_brief_statement_units(section_brief), start=1):
        cited_ids = unique_preserve_order(
            source_id.upper()
            for source_id in re.findall(r"\bS\d+\b", unit, flags=re.IGNORECASE)
        )
        unauthorized_ids = [source_id for source_id in cited_ids if source_id not in selected_set]
        if unauthorized_ids:
            issues.append(
                f"statement {index} cites evidence outside selected set: {','.join(unauthorized_ids)}"
            )
        if _brief_unit_contains_concrete_fact(unit) and not cited_ids:
            issues.append(f"statement {index} contains a concrete fact without an inline source id")
    return unique_preserve_order(issues)


def _conservative_fact_free_section_brief(language: str = "zh") -> str:
    if language == "en":
        return (
            "Answer the section's must-answer questions first, then organize only conclusions directly supported by current Evidence under comparable definitions. "
            "Explicitly narrow unsupported objects or dimensions and do not infer beyond the evidence. Include numbers, dates, ratings, and entity events only when selected Evidence explicitly supports them, with a source citation immediately after the statement."
        )
    return (
        "正文先回答本节必须问题，再按可比口径组织现有证据能够直接支持的结论；"
        "证据不足的对象或维度应明确限缩，不作推断。"
        "具体数字、日期、评级和实体事件只在选定证据明确支持时写入，并在对应陈述后标注来源。"
    )


def _repair_prewrite_section_brief_citations(
    *,
    runtime: "GraphRuntime",
    current_node: dict,
    section_brief: str,
    selected_evidence_ids: list[str],
    evidence_cards: list[dict],
    extra: dict[str, str],
    language: str = "zh",
) -> str:
    issues = _section_brief_fact_citation_issues(
        section_brief,
        selected_evidence_ids=selected_evidence_ids,
    )
    if not issues:
        return _normalize_brief_source_citations(section_brief)

    extra["prewrite_fact_citation_repair_attempted"] = "true"
    extra["prewrite_fact_citation_repair_reason"] = "; ".join(issues)
    if not selected_evidence_ids:
        extra["prewrite_fact_citation_repair_result"] = "fact_free_fallback_no_selected_evidence"
        return _conservative_fact_free_section_brief(language)

    selected_set = set(selected_evidence_ids)
    selected_cards = [
        card
        for card in evidence_cards
        if str(card.get("source_id", "")).strip().upper() in selected_set
    ]
    repair_prompt = (
        (
            "Mode: prewrite_fact_citation_repair\n\n"
            f"Current node title: {current_node.get('title', '')}\n"
            f"Current node goal: {current_node.get('goal', '')}\n"
            f"All Evidence IDs bound to the current node: {', '.join(selected_evidence_ids)}\n\n"
            f"Corresponding evidence cards:\n{format_evidence_cards(selected_cards)}\n\n"
            f"Section Brief to repair:\n{section_brief}\n\n"
            "Repair only the correspondence between concrete facts and source IDs in Section Brief. Do not change Write Readiness, Coverage Check, Evidence Boundaries, or Retrieval Targets, and do not select or narrow the bound evidence set. Write the repaired natural-language content in English."
        )
        if language == "en"
        else
        "Mode: prewrite_fact_citation_repair\n\n"
        f"当前节点标题：{current_node.get('title', '')}\n"
        f"当前节点目标：{current_node.get('goal', '')}\n"
        f"当前节点全部绑定 Evidence IDs：{', '.join(selected_evidence_ids)}\n\n"
        f"对应证据卡片：\n{format_evidence_cards(selected_cards)}\n\n"
        f"需要修复的 Section Brief：\n{section_brief}\n\n"
        "只修复 Section Brief 中具体事实与来源 ID 的对应关系，不改变 Write Readiness、Coverage Check、"
        "Evidence Boundaries 或 Retrieval Targets，也不要筛选或缩小绑定证据集合。"
    )
    try:
        repair_system_prompt = load_prompt(
            "analyst_prewrite_citation_repair.txt", language=language
        )
        repaired_output = runtime.llm_service.complete(
            "analyst",
            repair_system_prompt,
            repair_prompt,
        )
        extra["prewrite_fact_citation_repair_raw_output"] = repaired_output
    except Exception as exc:
        extra["prewrite_fact_citation_repair_error"] = str(exc)
        extra["prewrite_fact_citation_repair_result"] = "fact_free_fallback_after_error"
        return _conservative_fact_free_section_brief(language)

    repaired_sections = split_markdown_sections(repaired_output)
    repaired_brief = (
        repaired_sections.get("Section Brief", "").strip()
        or str(repaired_output or "").strip()
    )
    repaired_brief = _normalize_brief_source_citations(repaired_brief)
    remaining_issues = _section_brief_fact_citation_issues(
        repaired_brief,
        selected_evidence_ids=selected_evidence_ids,
    )
    if not repaired_brief or remaining_issues:
        extra["prewrite_fact_citation_repair_result"] = "fact_free_fallback_after_invalid_repair"
        if remaining_issues:
            extra["prewrite_fact_citation_repair_remaining_issues"] = "; ".join(remaining_issues)
        return _conservative_fact_free_section_brief(language)

    extra["prewrite_fact_citation_repair_result"] = "repaired"
    return repaired_brief


def _infer_prewrite_verdict(
    *,
    raw_verdict: str,
    section_brief: str,
    review_note: str,
    coverage_priorities: list[str],
    has_allowed_evidence: bool,
    allowed_evidence_count: int = 0,
    coverage_check: str = "",
    allowed_evidence_ids: list[str] | None = None,
) -> str:
    # Keep allowed_evidence_count for compatibility with existing callers, but do not
    # use a fixed source-count threshold. Admission is based on question coverage.
    del review_note, allowed_evidence_count
    if not str(section_brief).strip():
        return "needs_evidence"
    if not has_allowed_evidence:
        return "needs_evidence"
    normalized = _normalize_prewrite_verdict(raw_verdict)
    if normalized != "ready":
        return "needs_evidence"

    # In the actual prewrite path, require one coverage row per must-answer question.
    # A single evidence item may support many rows; source count itself is irrelevant.
    if allowed_evidence_ids is not None:
        rows = _parse_prewrite_coverage_rows(coverage_check)
        required_count = len([item for item in coverage_priorities if str(item).strip()])
        if required_count and len(rows) < required_count:
            return "needs_evidence"
        if any(row["status"] == "missing" for row in rows):
            return "needs_evidence"

        allowed_set = {str(source_id).strip().upper() for source_id in allowed_evidence_ids if str(source_id).strip()}
        for row in rows:
            if row["status"] not in {"covered", "partial"}:
                continue
            cited_ids = set(row["evidence_ids"])
            if not cited_ids or not cited_ids.intersection(allowed_set):
                return "needs_evidence"

    return "ready"


def _fallback_outline_review(state: "ReportState", *, outline_goals: list[str], global_cards: list[dict]) -> str:
    blueprint = state.get("report_blueprint") or {}
    top_sections = blueprint.get("top_level_sections", []) or []
    node_search_goals = blueprint.get("node_search_goals", {}) or {}
    missing_sections = len(top_sections) < 3
    missing_goals = any(not goals for goals in node_search_goals.values()) if node_search_goals else True
    weak_evidence = len(global_cards) < 2
    verdict = "pass"
    if missing_sections or missing_goals or weak_evidence:
        verdict = "revise"
    review_notes = [
        "Global thesis and report spine should remain explicit and testable.",
        "Top-level section boundaries should stay distinct to avoid scope drift.",
    ]
    gaps: list[str] = []
    overlaps: list[str] = []
    priorities: list[str] = []
    if missing_sections:
        gaps.append("Top-level section coverage is still thin for the current report scope.")
        priorities.append("Add or sharpen top-level sections so the report spine is complete.")
    if missing_goals:
        gaps.append("At least one leaf execution node lacks concrete search goals.")
        priorities.append("Make every leaf search goal specific enough for targeted evidence collection.")
    if weak_evidence:
        gaps.append("Global seed evidence is not yet strong enough for outline readiness.")
        priorities.append("Collect more high-signal cross-section evidence before writer admission.")
    if len(top_sections) >= 2 and len({str(section.get('title', '')).strip().lower() for section in top_sections}) < len(top_sections):
        overlaps.append("Some top-level section titles overlap and may duplicate scope.")
        priorities.append("Clarify adjacent section boundaries to reduce duplication.")
    if outline_goals and verdict != "pass":
        priorities.append(f"Stress-test this global goal with stronger evidence: {outline_goals[0]}")
    if not priorities and verdict != "pass":
        priorities.append("Refine section boundaries and search goals before allowing execution.")

    return (
        "## Outline Verdict\n"
        f"{verdict}\n\n"
        "## Outline Review Notes\n"
        f"{' '.join(review_notes)}\n\n"
        "## Gaps\n"
        f"{chr(10).join(f'- {item}' for item in gaps) if gaps else '- none'}\n\n"
        "## Overlaps\n"
        f"{chr(10).join(f'- {item}' for item in overlaps) if overlaps else '- none'}\n\n"
        "## Refinement Priorities\n"
        f"{chr(10).join(f'- {item}' for item in priorities) if priorities else '- none'}"
    )


def _count_keywords(text: str, keywords: tuple[str, ...]) -> int:
    lowered = text.lower()
    return sum(lowered.count(keyword) for keyword in keywords)


def _normalize_signal_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _extract_review_signal_texts(review_findings: str) -> dict[str, str]:
    signal_texts = {"unsupported": "", "missing_evidence": "", "structure": "", "other": ""}
    other_lines: list[str] = []
    for raw_line in review_findings.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("##"):
            continue
        line = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
        if not line:
            continue
        label, separator, remainder = line.partition(":")
        if not separator:
            other_lines.append(line)
            continue
        normalized_label = _normalize_signal_text(label)
        content = remainder.strip() or line
        if "unsupported claim" in normalized_label:
            signal_texts["unsupported"] = content
        elif "missing evidence" in normalized_label:
            signal_texts["missing_evidence"] = content
        elif "structure issue" in normalized_label:
            signal_texts["structure"] = content
        else:
            other_lines.append(content)
    signal_texts["other"] = " ".join(other_lines).strip()
    return signal_texts


def _contains_any_cue(text: str, cues: tuple[str, ...]) -> bool:
    normalized = _normalize_signal_text(text)
    return bool(normalized) and any(cue in normalized for cue in cues)


def _has_substantive_signal(text: str, cues: tuple[str, ...]) -> bool:
    normalized = _normalize_signal_text(text)
    if not normalized:
        return False
    if any(cue in normalized for cue in NEGATED_REVIEW_CUES):
        return False
    return any(cue in normalized for cue in cues)


def _infer_postwrite_failure_type(*, verdict: str, review_findings: str, postwrite_note: str, recovery_hint: str) -> str:
    hinted_type = _normalize_postwrite_failure_type(recovery_hint)
    if verdict == "pass":
        return "none"
    if recovery_hint.strip() and hinted_type in VALID_POSTWRITE_FAILURE_TYPES - {"none"}:
        return hinted_type

    combined_text = f"{review_findings}\n{postwrite_note}"
    if _contains_any_cue(combined_text, UNRESOLVED_FALLBACK_CUES):
        return "unresolved"
    if _contains_any_cue(combined_text, CONSERVATIVE_UNCLEAR_CUES):
        return "unclear"

    signal_texts = _extract_review_signal_texts(review_findings)
    evidence_signal = any(
        _has_substantive_signal(text, EVIDENCE_FALLBACK_CUES)
        for text in (
            signal_texts["unsupported"],
            signal_texts["missing_evidence"],
            signal_texts["other"],
            postwrite_note,
        )
    )
    writing_signal = any(
        _has_substantive_signal(text, WRITING_FALLBACK_CUES)
        for text in (
            signal_texts["structure"],
            signal_texts["other"],
            postwrite_note,
        )
    )

    if evidence_signal and writing_signal:
        return "mixed"
    if writing_signal:
        return "writing"
    if evidence_signal:
        return "evidence"
    return "unclear"


def run_analyst(state: "ReportState", runtime: "GraphRuntime") -> dict:
    started_at = datetime.now(timezone.utc)
    research_current_date = str(state.get("research_current_date", "")).strip()
    research_current_year = int(state.get("research_current_year", 0) or 0)
    if not research_current_date or research_current_year <= 0:
        research_now = datetime.now().astimezone()
        research_current_date = research_now.date().isoformat()
        research_current_year = research_now.year
    mode = _resolve_mode(state)
    prompt_name = {
        "outline_review": "analyst_outline_review.txt",
        "prewrite": "analyst_prewrite.txt",
        "postwrite": "analyst_postwrite.txt",
    }[mode]
    language = state_output_language(state)
    system_prompt = load_prompt(prompt_name, language=language)
    active_node = state["current_node_id"] or "GLOBAL"
    _verbose_print(runtime, f"[START] analyst mode={mode} node={active_node}")
    extra: dict[str, str] = {"mode": mode}

    if mode == "outline_review":
        blueprint = state.get("report_blueprint") or {}
        outline_goals = unique_preserve_order(
            [
                str(blueprint.get("global_thesis", "")).strip(),
                str(blueprint.get("report_spine", "")).strip(),
            ]
            + [str(item).strip() for item in state.get("outline_refinement_focus", []) if str(item).strip()]
        )
        global_seed_ids = unique_preserve_order(
            [str(source_id).strip() for source_id in state.get("global_seed_evidence_ids", []) if str(source_id).strip()]
            + list((state.get("evidence_master_ledger", {}).get("node_allowed_evidence_ids", {}) or {}).get("GLOBAL", []))
        )
        global_cards = EvidenceRegistry(state["evidence_registry"]).to_cards(global_seed_ids)
        node_index_lines = "\n".join(
            f"- {str(node.get('node_id', '')).strip()}: {str(node.get('title', '')).strip() or ('Unnamed node' if language == 'en' else '未命名节点')}"
            for node in state.get("outline_nodes", [])
            if bool(node.get("is_leaf", True)) and str(node.get("node_id", "")).strip()
        ) or "- none"
        evidence_lines = "\n".join(
            f"- [{card['source_id']}] {card['title']} | {truncate(str(card.get('snippet', '')), 320)}"
            for card in global_cards
        ) or "- none"
        retrieval_usage = dict(state.get("retrieval_usage_summary", {}) or {})
        outline_tavily_used = max(0, int(retrieval_usage.get("outline_tavily_call_count", 0) or 0))
        outline_tavily_budget = max(0, int(runtime.config.max_tavily_calls_outline))
        outline_tavily_remaining = max(0, outline_tavily_budget - outline_tavily_used)
        outline_refinement_completed = max(0, int(state.get("outline_iteration_count", 0) or 0))
        outline_refinement_max = max(0, int(state.get("max_outline_refinement_rounds", 0) or 0))
        outline_refinement_remaining = max(0, outline_refinement_max - outline_refinement_completed)
        outline_round_pending = bool(state.get("outline_retrieval_round_pending", False))
        outline_round_query_count = max(
            0, int(state.get("outline_retrieval_round_query_count", 0) or 0)
        )
        outline_refinement_remaining_after_active_round = max(
            0,
            outline_refinement_max
            - outline_refinement_completed
            - (1 if outline_round_pending else 0),
        )
        next_fresh_search_round_available = (
            outline_refinement_remaining_after_active_round > 0
            if outline_round_pending
            else outline_refinement_remaining > 0
        )
        extra["outline_tavily_budget"] = str(outline_tavily_budget)
        extra["outline_tavily_used"] = str(outline_tavily_used)
        extra["outline_tavily_remaining"] = str(outline_tavily_remaining)
        extra["outline_refinement_rounds_max"] = str(outline_refinement_max)
        extra["outline_refinement_rounds_completed"] = str(outline_refinement_completed)
        extra["outline_refinement_rounds_remaining"] = str(outline_refinement_remaining)
        extra["outline_retrieval_round_pending"] = str(outline_round_pending).lower()
        extra["outline_retrieval_round_query_count"] = str(outline_round_query_count)
        outline_query_history = format_outline_query_history(state, language=language)
        if outline_round_pending:
            round_budget_text = (
                f"当前正在评审第 {outline_refinement_completed + 1} 轮真实检索形成的大纲（本轮实际 query_count={outline_round_query_count}）。"
                "本次 Analyst 评审以及 revise 后 Planner 对意见的必要修订仍属于同一轮，不会重复计数；"
                f"这轮最终结算后还可开始 {outline_refinement_remaining_after_active_round} 轮新的真实检索。"
            )
        else:
            round_budget_text = (
                "当前评审不对应一个待结算的真实检索轮；单纯 Analyst review 和 Planner 结构修订不会单独消耗研究更新轮次。"
            )
        if language == "en":
            round_budget_text = (
                f"The outline under review was formed by real retrieval round {outline_refinement_completed + 1} (query_count={outline_round_query_count}). This Analyst review and any necessary Planner revision after revise belong to the same round and do not count twice; after it closes, {outline_refinement_remaining_after_active_round} new real-retrieval round(s) may begin."
                if outline_round_pending
                else "This review does not correspond to a pending real-retrieval round; Analyst review and Planner structural revision alone do not consume a research-update round."
            )
            user_prompt = (
                "Mode: outline_review\n\n"
                f"Original user query (the highest-priority basis for final review):\n{state['user_query']}\n\n"
                f"Unified research time reference: {research_current_date} ({research_current_year}). Review relative-time requirements such as current, latest, and recent years against this reference. For annual rankings, reports, statistics, ratings, regulations, or database versions, check whether the latest release was reasonably verified and distinguish release/edition year, underlying data year or period, and effective date. Older material may represent history or a verified publication lag; it must not downgrade a current task into an old-year task.\n\n"
                f"Background normalized query (for supplementary understanding and disambiguation only; the original query prevails in any conflict):\n{state['normalized_query']}\n\n"
                f"Current complete outline (verbatim Planner output):\n{str(state.get('research_plan', '')).split('## Dynamic Outline Status', 1)[0].strip() or 'none'}\n\n"
                f"System-assigned leaf-node index (use N identifiers when referring to nodes):\n{node_index_lines}\n\n"
                f"Compact index of admitted evidence:\n{evidence_lines}\n\n"
                f"Outline-stage Tavily budget: total {outline_tavily_budget}; used {outline_tavily_used}; remaining {outline_tavily_remaining}.\n"
                f"Outline research-update rounds: maximum {outline_refinement_max}; completed {outline_refinement_completed}; remaining by settled rounds {outline_refinement_remaining}. {round_budget_text} Is a fresh search round still available: {'yes' if next_fresh_search_round_available else 'no'}. Near the limit, classify as blocking only gaps that truly affect the user's core answer and still have an executable resolution path; do not continue for field symmetry, more sources, more years, or other low-marginal-value enhancements, but do not disguise an unreliable core answer as complete merely because rounds are nearly exhausted.\n\n"
                f"Executed outline-retrieval history (preserves the Retriever's original problem/query and actual newly admitted evidence; use it only to determine what was tried, what produced results, and the difference between unsearched and searched-with-no-new-evidence. Treat the current complete outline as the sole current state for objects, structure, Questions, and Evidence bindings; a historical query does not prove the current outline still contains that object):\n{outline_query_history}\n\n"
                "Apply the system prompt and return the raw complete-outline review in English. A pass ends the entire outline stage immediately, so do not defer unexecuted core retrieval to prewrite or Writer. If a core dimension has not been reasonably searched, a research-update round remains, and a clear public-retrieval path exists, list it as a blocking revise gap. If Tavily budget remains but no new research-update round is available, a new search is not executable in this workflow; assess whether current evidence plus explicit limitations is enough, passing when it is and preserving an unresolved core limitation when it is not. Judge blocking gaps at the delivery level of the original user request; once a core object or dimension has a reliable principal answer and evidence-grounded limitations, do not promote every further occupation, region, year, metric, institution, or source subdivision into a new blocker. If downstream work depends on a finite enumerable object set, verify that Planner has instantiated the actual objects in the latest outline; a plan to organize, confirm, or select them later is not an instantiated set. Minor non-blocking boundary uncertainty may remain as a limitation. Determine the current set only from the latest complete outline. Your output goes to Planner without semantic filtering."
            )
        else:
            user_prompt = (
            "Mode: outline_review\n\n"
            f"原始用户问题（最终评审必须以此为最高需求依据）：\n{state['user_query']}\n\n"
            f"本次研究的统一时间基准：{research_current_date}（{research_current_year}年）。评审‘目前’、‘当前’、‘最新’、‘最近几年’等要求时必须以此为准。对年度榜单、报告、统计、评级、法规或数据库版本，应检查最新发布版本是否已被合理核验，并区分发布/版次年份、底层数据年度或统计期和生效日期；较旧资料只能作为历史或已验证的最新可得资料时滞，不能把当前任务降格成旧年份任务。\n\n"
            f"Background 规范化问题（仅作补充理解和消歧，若与原始问题冲突，以原始问题为准）：\n{state['normalized_query']}\n\n"
            f"当前完整大纲（Planner 原样输出）：\n{str(state.get('research_plan', '')).split('## Dynamic Outline Status', 1)[0].strip() or 'none'}\n\n"
            f"系统分配的叶子节点编号索引（评审意见引用 N 编号时使用）：\n{node_index_lines}\n\n"
            f"已接纳证据精简索引：\n{evidence_lines}\n\n"
            f"大纲阶段 Tavily 检索预算：总计 {outline_tavily_budget} 次；已使用 {outline_tavily_used} 次；剩余 {outline_tavily_remaining} 次。\n"
            f"大纲研究更新轮次：上限 {outline_refinement_max} 轮；已完成 {outline_refinement_completed} 轮；按已结算轮次计算尚余 {outline_refinement_remaining} 轮。{round_budget_text} 下一轮 fresh search 是否仍有轮次额度：{'是' if next_fresh_search_round_available else '否'}。轮次接近上限时，只把真正会影响用户核心回答且仍存在可执行解决路径的缺口作为 revise 理由，不要为了字段对称、更多来源、更多年份或其他低边际收益增强继续循环；但也不能仅因为轮次将尽就把仍无法可靠回答的核心任务伪装成完成。\n\n"
            f"已执行的大纲检索历史（保留 Retriever 原始 problem/query 与实际新增证据；只用于判断以前尝试过什么、哪些路径已有结果，以及区分‘尚未检索’和‘已检索但未产生新增证据’。判断当前研究对象、当前结构、当前 Question 和当前 Evidence 绑定时，必须以‘当前完整大纲’为唯一当前状态；不得因为历史 query 曾出现某对象，就推断当前大纲仍包含该对象）：\n{outline_query_history}\n\n"
            "请按 system prompt 对完整大纲给出原始评审意见。特别注意：pass 会立即结束整个大纲阶段，不能把尚未执行的用户核心检索留给后续 prewrite/Writer；如果核心维度尚未合理检索、仍有可用大纲研究更新轮次、存在明确公开检索路径，应把它作为 revise 的阻塞缺口，而不是把剩余预算理解成‘后续可以补’。如果 Tavily 仍有余额但已经没有新的研究更新轮次，新检索就不是当前流程中的可执行解决路径，不能仅以‘还能搜’作为 revise 理由。此时应判断现有证据加明确限制是否已经足以可靠回答；若足够则主动收敛，若确实仍不足则如实保留为无法在当前额度内解决的核心问题。判断 blocking gap 时按原始用户要求的交付层级判断：核心对象或核心维度已有可靠主要回答和有依据的限制说明后，不要因为还能继续拆出更多职业、地区、年份、指标、机构或来源就把这些子项重新升级为阻塞性核心缺口。若下游核心研究依赖有限、可枚举的固定对象集合，还要检查 Planner 是否已经把具体对象真正写入当前大纲；‘以后整理/确认/筛选对象’的计划不等于对象集合已经落实。少量非阻塞性边界不确定可以通过操作性集合和局限说明处理，不应要求绝对唯一名单。判断‘当前集合是谁’只能读取最新完整大纲，不能从历史检索记录反推。你的输出将不经语义过滤直接交给 Planner。"
            )

        status = "ok"
        try:
            output = runtime.llm_service.complete("analyst", system_prompt, user_prompt)
        except Exception as exc:
            if not runtime.config.offline_fallback:
                raise
            output = _fallback_outline_review(state, outline_goals=outline_goals, global_cards=global_cards)
            status = "fallback"
            extra["reason"] = str(exc)

        extra["analyst_raw_output"] = output
        sections = split_markdown_sections(output)
        raw_verdict = sections.get("Outline Verdict", "").strip()
        verdict = _normalize_outline_review_verdict(raw_verdict)
        if not raw_verdict:
            verdict = "revise"
            extra["format_warning"] = "missing_outline_verdict"
        review_notes = (
            sections.get("Outline Review Notes", "").strip()
            or sections.get("Review Notes", "").strip()
            or sections.get("Analysis Notes", "").strip()
        )
        gaps = _parse_outline_review_items(sections.get("Gaps", ""))
        overlaps = _parse_outline_review_items(sections.get("Overlaps", ""))
        refinement_priorities = _parse_outline_review_items(sections.get("Refinement Priorities", ""))
        warnings: list[str] = []
        outline_issue_types: list[str] = []
        extra["verdict"] = verdict
        run_logs = state["run_logs"] + [
            build_node_log(
                node_name="analyst",
                started_at=started_at,
                input_summary=truncate(user_prompt),
                output_summary=f"outline_review {verdict}",
                status=status,
                extra=extra,
            )
        ]
        _verbose_print(runtime, f"[END] analyst mode=outline_review node=GLOBAL verdict={verdict}")
        result = {
            "outline_review_verdict": verdict,
            "outline_review_notes": review_notes,
            "outline_review_gaps": gaps,
            "outline_review_overlaps": overlaps,
            "outline_review_warnings": warnings,
            "outline_refinement_focus": refinement_priorities,
            "outline_issue_types": outline_issue_types,
            "outline_review_raw": str(output or "").strip(),
            "run_logs": run_logs,
        }
        return result

    current_node = _get_current_node(state)
    node_id = current_node["node_id"]
    section_contract = _get_section_contract(state, current_node)
    evidence_scope = _sanitize_evidence_scope(section_contract.get("evidence_scope") or current_node.get("evidence_scope"))
    allowed_evidence_ids = _resolve_allowed_evidence_ids(state, node_id, {**section_contract, "evidence_scope": evidence_scope})
    candidate_evidence_ids = list(allowed_evidence_ids)
    # The node binding is the Writer evidence boundary. Prewrite Analyst checks
    # sufficiency/coverage but no longer narrows the bound evidence into a second
    # selected subset. Keep selected_evidence_ids equal to the full allowed set
    # for checkpoint/schema compatibility with the rest of the pipeline.
    selected_evidence_ids = list(candidate_evidence_ids)
    active_evidence_ids = list(candidate_evidence_ids)
    evidence_cards = (
        EvidenceRegistry(state["evidence_registry"]).to_cards(active_evidence_ids)
        if active_evidence_ids
        else []
    )
    extra["node_id"] = node_id
    must_answer_questions = [
        str(item).strip()
        for item in section_contract.get("must_answer_questions", current_node.get("open_questions", []))
        if str(item).strip()
    ]
    question_lines = "\n".join(f"- {item}" for item in must_answer_questions) or "- none"
    current_outline_text = (
        str(state.get("research_plan", ""))
        .split("## Dynamic Outline Status", 1)[0]
        .strip()
    )

    if mode == "postwrite":
        draft_section = str(state["draft_sections"].get(node_id, "")).strip()
        if not draft_section:
            raise ValueError(f"analyst postwrite requires an existing draft for node '{node_id}'.")
        section_brief = str(section_contract.get("section_brief", "")).strip()
        if not section_brief:
            raise ValueError(f"analyst postwrite requires a section brief for node '{node_id}'.")
        postwrite_attempt = (
            1
            + sum(
                1
                for log in state["run_logs"]
                if log.get("node_name") == "analyst"
                and str((log.get("extra") or {}).get("mode", "")) == "postwrite"
                and str((log.get("extra") or {}).get("node_id", "")) == node_id
            )
        )
        review_note = state["node_review_notes"].get(node_id, "").strip()
        user_prompt = (
            (
                "Mode: postwrite\n\n"
                f"Original user query (defines the global scope of the full report):\n{state['user_query']}\n\n"
                f"Normalized user query:\n{state['normalized_query']}\n\n"
                f"Current complete outline (for the current section's role in the full report; assess only this section and do not evaluate or rewrite other nodes):\n{current_outline_text or '- none'}\n\n"
                f"Unified research time reference: {research_current_date} ({research_current_year}).\n\n"
                f"Current node id: {node_id}\nCurrent node title: {current_node['title']}\nCurrent node goal: {current_node['goal']}\n"
                f"Must-answer questions:\n{question_lines}\n\nSection Brief:\n{section_brief}\n\nPrewrite review note:\n{review_note or '- none'}\n\n"
                f"Evidence Scope: {evidence_scope}\nCurrently authorized evidence ids: {', '.join(allowed_evidence_ids) or 'none'}\n"
                f"Currently authorized evidence cards:\n{format_evidence_cards(evidence_cards)}\n\nCurrent node draft:\n{draft_section}\n\n"
                "In addition to normal evidence and structure checks, strictly distinguish internal system process from normal research limitations. Direct exposure of mechanisms such as Agent/node/Evidence Registry/Evidence Card/Evidence ID/binding scope/Retriever/current retrieval/search or retrieval budget/system state requires fail.\n"
                "Do not treat objective statements about incomplete public disclosure, missing continuous-year data, undisclosed years, incomparable fiscal years or statistical definitions, inability to calculate a unified CAGR, or inability to confirm a continuous series from public disclosure as prompt leakage. These are normal data-availability and comparability limitations in a research report.\n"
                "Also check whether the prose wrongly upgrades 'the current system did not obtain material' into strong claims that something was never disclosed, does not exist worldwide, or was never published by any institution. Unless authorized Evidence supports such a claim, return fail and require restrained wording limited to verifiable public information as of the research cutoff.\n"
                "If Postwrite Verdict=pass, also determine whether the passed section established, from authorized Evidence, a factual correction affecting multiple later sections—for example a fixed object set, core time range, comparison definition used throughout, or corrected entity identity. Normally write none for Global Scope Update. Only when such a cross-section factual correction truly exists, briefly state the fact and its impact without modifying the outline yourself. If verdict is not pass, Global Scope Update must be none. Write all natural-language review content in English.\n"
            )
            if language == "en"
            else
            "Mode: postwrite\n\n"
            f"原始用户问题（决定整篇报告的全局任务边界）：\n{state['user_query']}\n\n"
            f"规范化用户问题：\n{state['normalized_query']}\n\n"
            f"当前完整大纲（用于判断当前小节在整篇报告中的职责；只检查当前小节，不评价或改写其他节点）：\n{current_outline_text or '- none'}\n\n"
            f"本次研究的统一时间基准：{research_current_date}（{research_current_year}年）。\n\n"
            f"当前节点 id：{node_id}\n"
            f"当前节点标题：{current_node['title']}\n"
            f"当前节点目标：{current_node['goal']}\n"
            f"必须回答的问题：\n{question_lines}\n\n"
            f"章节简报：\n{section_brief}\n\n"
            f"写前评审说明：\n{review_note or '- none'}\n\n"
            f"Evidence Scope：{evidence_scope}\n"
            f"当前合法 evidence ids：{', '.join(allowed_evidence_ids) or 'none'}\n"
            f"当前合法证据卡片：\n{format_evidence_cards(evidence_cards)}\n\n"
            f"当前节点草稿：\n{draft_section}\n\n"
            "除常规证据与结构检查外，严格区分内部系统过程与正常研究限制。直接暴露 Agent/node/Evidence Registry/Evidence Card/Evidence ID/绑定范围/Retriever/本次检索/搜索或检索预算/系统状态等内部机制，应判 fail。\n"
            "但不得仅因为正文客观说明公开披露不完整、连续年份数据缺失、部分年份未披露、不同财年或统计口径不可直接比较、无法形成统一 CAGR、截至资料截点尚无法从公开披露确认连续序列，就判定为 prompt leakage。这些属于正常研究报告的数据可得性和可比性限制。\n"
            "同时检查正文是否把‘本系统当前没有获得资料’错误升级为‘客观上从未披露/世界范围不存在/没有任何机构发布’等强不存在结论；除非合法 Evidence 足以支持这种强结论，否则应判 fail 并要求降为截至资料截点的可核实公开资料范围。\n"
            "若 Postwrite Verdict=pass，还必须判断当前已通过章节是否依据合法 Evidence 确认了会影响后续多个章节的全局事实修正，例如固定研究对象集合、核心时间范围、贯穿后文的比较口径或主体身份发生事实性纠正。正常情况 Global Scope Update 写 none；只有确实存在这种跨后文范围修正时才简洁描述事实更新及其影响，不要自己修改大纲。若 verdict 不是 pass，Global Scope Update 必须写 none。\n"
        )
    else:
        user_prompt = (
            (
                "Mode: prewrite\n\n"
                f"Original user query (defines the global scope of the full report):\n{state['user_query']}\n\n"
                f"Normalized user query:\n{state['normalized_query']}\n\n"
                f"Current complete outline (for understanding this section's role and later nodes; assess only this section):\n{current_outline_text or '- none'}\n\n"
                f"Unified research time reference: {research_current_date} ({research_current_year}).\n\n"
                f"Current node id: {node_id}\nCurrent node title: {current_node['title']}\nCurrent node goal: {current_node['goal']}\n"
                f"Must-answer questions:\n{question_lines}\n\nEvidence Scope: {evidence_scope}\nAuthorized evidence ids: {', '.join(candidate_evidence_ids) or 'none'}\n"
                f"Currently authorized evidence cards:\n{format_evidence_cards(evidence_cards)}\n\n"
                "Check every must-answer question individually and do not mistake topical relevance for direct support. Output must contain the English headings Write Readiness, Coverage Check, Section Brief, Evidence Boundaries, and Retrieval Targets. Write Readiness must be exactly ready or needs_evidence. Prewrite release depends on question coverage, not a fixed evidence count. Every covered or partial item must name the authorized evidence id that directly supports it. One item may support multiple questions, but several merely topical items cannot replace missing content. Judge sufficiency and identify gaps; do not select a smaller Writer-visible subset from the bound evidence. If Evidence Scope=global, the authorized range above is the complete current Evidence Registry; do not mechanically return needs_evidence merely because this node's own bound Evidence count is zero. Return ready when the global pool is sufficient for the synthesis. Return needs_evidence with Retrieval Targets only when the node truly requires a new fact absent from the global pool and essential to an explicit user requirement. Write all natural-language content in English."
            )
            if language == "en"
            else
            "Mode: prewrite\n\n"
            f"原始用户问题（决定整篇报告的全局任务边界）：\n{state['user_query']}\n\n"
            f"规范化用户问题：\n{state['normalized_query']}\n\n"
            f"当前完整大纲（用于理解当前小节在整篇报告中的职责和后续节点；本次仍只检查当前小节）：\n{current_outline_text or '- none'}\n\n"
            f"本次研究的统一时间基准：{research_current_date}（{research_current_year}年）。\n\n"
            f"当前节点 id：{node_id}\n"
            f"当前节点标题：{current_node['title']}\n"
            f"当前节点目标：{current_node['goal']}\n"
            f"必须回答的问题：\n{question_lines}\n\n"
            f"Evidence Scope：{evidence_scope}\n"
            f"合法 evidence ids：{', '.join(candidate_evidence_ids) or 'none'}\n"
            f"当前合法证据卡片：\n{format_evidence_cards(evidence_cards)}\n\n"
            "请逐个检查必须回答的问题，不要把主题相关误判为直接支持。"
            "输出必须包含这些英文段落标题：Write Readiness、Coverage Check、Section Brief、Evidence Boundaries、Retrieval Targets。"
            "Write Readiness 只能是 ready 或 needs_evidence。"
            "写前放行只看问题覆盖，不设固定证据条数。每个 covered 或 partial 都必须标出直接支持它的允许 evidence id；"
            "同一条证据可以覆盖多个问题，但多条仅主题相关的证据不能替代缺失内容。你只判断证据是否足够及缺口在哪里，不再从绑定证据中筛选 Writer 可见证据。"
            "若 Evidence Scope=global，上述合法证据范围就是当前整个 Evidence Registry；不要因为该节点自身 bound Evidence 为 0 就机械判 needs_evidence。只要全局资料池已足够完成综合任务，应判 ready。只有节点确实要求一个全局资料池中不存在、且对用户明确要求关键的新事实时，才判 needs_evidence 并给出 Retrieval Targets。"
        )
    status = "ok"
    try:
        output = runtime.llm_service.complete("analyst", system_prompt, user_prompt)
    except Exception as exc:
        if not runtime.config.offline_fallback:
            raise
        if mode == "postwrite":
            output = _fallback_postwrite(
                current_node,
                section_brief=str(section_contract.get("section_brief", "")).strip(),
                draft_section=str(state["draft_sections"].get(node_id, "")),
                evidence_cards=evidence_cards,
                language=language,
            )
        else:
            output = _fallback_prewrite(current_node, evidence_cards, language)
        status = "fallback"
        extra["reason"] = str(exc)

    if mode == "postwrite":
        raw_postwrite_output_empty = not str(output or "").strip()
        original_sections = split_markdown_sections(output)
        sections = dict(original_sections)
        missing_sections = _missing_postwrite_sections(sections)
        format_repair_attempted = False
        if missing_sections:
            format_repair_attempted = True
            repair_prompt = (
                (
                    "Mode: postwrite_format_repair\n\n"
                    f"Your previous postwrite review omitted required sections: {', '.join(missing_sections)}. Rewrite the same review conclusion using this exact Markdown template:\n\n"
                    "## Postwrite Verdict\npass OR fail\n\n## Review Findings\n- Unsupported claims: ...\n- Missing evidence: ...\n- Structure issues: ...\n\n"
                    "## Recovery Type\nwriting OR evidence OR mixed OR unresolved OR unclear\n\n## Postwrite Note\nOne short English paragraph.\n\n"
                    "## Global Scope Update\nnone, or only when verdict=pass, an authorized-Evidence-supported global scope correction affecting multiple later nodes.\n\n"
                    f"Original output to repair:\n{output}"
                )
                if language == "en"
                else
                "Mode: postwrite_format_repair\n\n"
                "你上一次 postwrite review 遗漏了必需段落。"
                f"缺失段落标题：{', '.join(missing_sections)}。\n"
                "请用下面的精确 Markdown 模板重写同一个评审结论。\n\n"
                "## Postwrite Verdict\n"
                "pass OR fail\n\n"
                "## Review Findings\n"
                "- Unsupported claims: ...\n"
                "- Missing evidence: ...\n"
                "- Structure issues: ...\n\n"
                "## Recovery Type\n"
                "writing OR evidence OR mixed OR unresolved OR unclear\n\n"
                "## Postwrite Note\n"
                "一个简短段落。\n\n"
                "## Global Scope Update\n"
                "none，或仅在 verdict=pass 时给出有合法 Evidence 支持、会影响后续多个节点的全局范围修正。\n\n"
                "需要修复的原始输出：\n"
                f"{output}"
            )
            try:
                repair_system_prompt = load_prompt("analyst_postwrite_repair.txt", language=language)
                repaired_output = runtime.llm_service.complete("analyst", repair_system_prompt, repair_prompt)
            except Exception as exc:
                repaired_output = output
                if not runtime.config.offline_fallback:
                    raise
                status = "fallback"
                extra["format_repair_error"] = str(exc)
            repaired_sections = split_markdown_sections(repaired_output)
            merged_sections = dict(original_sections)
            for title, value in repaired_sections.items():
                if not str(merged_sections.get(title, "")).strip():
                    merged_sections[title] = value
            sections = merged_sections
            missing_sections = _missing_postwrite_sections(sections)
            output = repaired_output

        extra["analyst_raw_output"] = str(output or "").strip()
        raw_verdict = sections.get("Postwrite Verdict", "").strip()
        review_findings = sections.get("Review Findings", "").strip()
        raw_critical_quality_issues = sections.get("Critical Quality Issues", "").strip()
        raw_recovery_hint = (
            sections.get("Recovery Type", "").strip()
            or sections.get("Recovery Hint", "").strip()
        )
        raw_postwrite_note = sections.get("Postwrite Note", "").strip()
        raw_global_scope_update = sections.get("Global Scope Update", "").strip()
        fallback_note = sections.get("Analysis Notes", "").strip()
        verdict = _normalize_postwrite_verdict(raw_verdict)
        if missing_sections:
            verdict = "invalid"
        if format_repair_attempted:
            extra["format_repair_attempted"] = "true"
        if missing_sections:
            extra["invalid_missing_fields"] = ", ".join(missing_sections)
            _verbose_print(
                runtime,
                f"[POSTWRITE-INVALID] node={node_id} missing_fields={', '.join(missing_sections)}",
            )
        if not review_findings:
            review_findings = "\n".join(
                [
                    (
                        "- Unsupported claims: none noted."
                        if verdict == "pass"
                        else "- Unsupported claims: postwrite review could not validate the draft against the allowed evidence."
                    ),
                    (
                        "- Missing evidence: none blocking."
                        if verdict == "pass"
                        else "- Missing evidence: planner cannot confirm section readiness from the current postwrite output."
                    ),
                    (
                        "- Structure issues: none blocking."
                        if verdict == "pass"
                        else "- Structure issues: the postwrite output was incomplete or the draft needs revision before lock."
                    ),
                ]
            )
        postwrite_note = (
            raw_postwrite_note
            or fallback_note
            or (
                "Draft is supported by the bound evidence and stays within the section brief."
                if verdict == "pass"
                else "Postwrite review did not produce a valid pass verdict; planner should keep this node blocked."
            )
        )
        style_findings = _postwrite_audit_style_findings(draft_section)
        style_forced_fail = bool(style_findings and verdict == "pass")
        if style_findings:
            style_bullet = "- Structure issues: draft contains internal audit-style language unsuitable for final report prose: " + "; ".join(style_findings) + "."
            review_findings = "\n".join(part for part in [review_findings, style_bullet] if part).strip()
            extra["style_gate_failures"] = "; ".join(style_findings)
            if style_forced_fail and verdict != "invalid":
                verdict = "fail"
                raw_recovery_hint = "writing"
                postwrite_note = (
                    "Rewrite as formal research-report prose. Keep the evidence boundaries, remove internal process language, and place citations only after supported claims."
                )
        missing_inline_citations = bool(selected_evidence_ids) and bool(
            section_contract.get("missing_inline_citations", False)
        )
        if missing_inline_citations:
            citation_bullet = (
                "- Missing evidence: the node has allowed evidence, but the draft contains no valid inline source citation."
            )
            review_findings = "\n".join(
                part for part in [review_findings, citation_bullet] if part
            ).strip()
            extra["missing_inline_citations"] = "true"
            if verdict != "invalid":
                verdict = "fail"
                raw_recovery_hint = "writing"
                postwrite_note = (
                    "Rewrite the current section only and place valid inline citations such as [S1] "
                    "immediately after the claims supported by the allowed evidence."
                )

        contract_findings = _postwrite_output_contract_findings(
            current_node=current_node,
            section_contract=section_contract,
            draft_section=draft_section,
        )
        contract_forced_fail = bool(contract_findings and verdict == "pass")
        if contract_findings:
            contract_bullet = "- Structure issues: draft violates the citation output contract: " + "; ".join(contract_findings) + "."
            review_findings = "\n".join(part for part in [review_findings, contract_bullet] if part).strip()
            extra["output_contract_failures"] = "; ".join(contract_findings)
            if contract_forced_fail and verdict != "invalid":
                verdict = "fail"
                raw_recovery_hint = "writing"
                postwrite_note = (
                    "Rewrite the current section only and use only bracketed source citations such as [S1] or [S1,S2] without reference prose inside the brackets."
                )
        critical_quality_issues = _normalize_critical_quality_issues(
            raw_critical_quality_issues,
            review_findings=review_findings,
            postwrite_note=postwrite_note,
            style_findings=style_findings,
            draft_section=draft_section,
        )
        if critical_quality_issues:
            issue_labels = {
                "truncated": "truncated or incomplete ending" if language == "en" else "正文截断或结尾不完整",
                "prompt_leakage": "internal prompt or process leakage" if language == "en" else "正文泄露内部提示或流程语言",
            }
            quality_bullet = "- Structure issues: " + ("; " if language == "en" else "；").join(
                issue_labels.get(issue, issue) for issue in critical_quality_issues
            ) + ("." if language == "en" else "。")
            review_findings = "\n".join(
                part for part in [review_findings, quality_bullet] if part
            ).strip()
            extra["critical_quality_issues"] = ",".join(critical_quality_issues)
            if verdict != "invalid":
                verdict = "fail"
                raw_recovery_hint = "writing"
                postwrite_note = (
                    "Rewrite only the current section in formal English research-report prose: complete any truncated content and remove all internal prompts, node contracts, evidence-card descriptions, and writing instructions, retaining only prose suitable for the final report."
                    if language == "en"
                    else "只重写当前章节，使用正式研究报告语体：补全被截断的内容，并删除所有内部提示、节点契约、证据卡说明和写作指令，只保留可直接进入最终报告的正式正文。"
                )

        global_scope_update = _normalize_global_scope_update(raw_global_scope_update)
        if verdict != "pass":
            global_scope_update = ""
        if global_scope_update:
            extra["global_scope_update"] = global_scope_update

        failure_type = _infer_postwrite_failure_type(
            verdict=verdict,
            review_findings=review_findings,
            postwrite_note=postwrite_note,
            recovery_hint=raw_recovery_hint,
        )
        stored_note = "\n\n".join(part for part in [review_findings, postwrite_note] if part).strip()
        section_contracts = {
            existing_node_id: dict(contract)
            for existing_node_id, contract in state["section_contracts"].items()
        }
        updated_contract = dict(section_contract)
        updated_contract["postwrite_verdict"] = verdict
        updated_contract["postwrite_note"] = stored_note
        updated_contract["postwrite_failure_type"] = failure_type
        updated_contract["recovery_action"] = "none"
        updated_contract["missing_inline_citations"] = missing_inline_citations
        updated_contract["critical_quality_issues"] = critical_quality_issues
        updated_contract["global_scope_update"] = global_scope_update
        updated_contract["global_scope_update_applied"] = False
        section_contracts[node_id] = updated_contract
        failure_source = "none"
        if verdict in {"fail", "invalid"}:
            if status == "fallback" and extra.get("reason"):
                failure_source = "tool_error"
            elif raw_postwrite_output_empty:
                failure_source = "analyst_empty_output"
            elif missing_sections:
                failure_source = "analyst_format_error"
            else:
                failure_source = "draft_quality"
        extra["verdict"] = verdict
        extra["failure_type"] = failure_type
        extra["failure_source"] = failure_source
        run_logs = state["run_logs"] + [
            build_node_log(
                node_name="analyst",
                started_at=started_at,
                input_summary=truncate(user_prompt),
                output_summary=f"{node_id} | postwrite {verdict}",
                status=status,
                extra=extra,
            )
        ]
        _verbose_print(runtime, f"[END] analyst mode=postwrite node={node_id} verdict={verdict}")
        return {
            "section_contracts": section_contracts,
            "run_logs": run_logs,
        }

    sections = split_markdown_sections(output)
    section_brief = sections.get("Section Brief", "").strip() or output.strip()
    coverage_check = (
        sections.get("Coverage Check", "").strip()
        or sections.get("Coverage Assessment", "").strip()
        or sections.get("Coverage Priorities", "").strip()
    )
    review_note = (
        sections.get("Evidence Boundaries", "").strip()
        or sections.get("Review Notes", "").strip()
    )
    if not review_note or review_note.strip().lower() in {"none", "n/a", "na"}:
        review_note = (
            "Write only what authorized Evidence directly supports and qualify non-critical limitations conservatively."
            if language == "en"
            else "只写允许证据能够直接支持的内容；对非关键局限使用审慎限定。"
        )

    # Do not perform a second Analyst evidence-selection pass. Every evidence
    # item already bound to this node remains visible to Writer.
    selected_evidence_ids = list(candidate_evidence_ids)
    section_brief = _repair_prewrite_section_brief_citations(
        runtime=runtime,
        current_node=current_node,
        section_brief=section_brief,
        selected_evidence_ids=selected_evidence_ids,
        evidence_cards=evidence_cards,
        extra=extra,
        language=language,
    )

    must_answer_questions = [
        str(item).strip()
        for item in section_contract.get("must_answer_questions", current_node.get("open_questions", []))
        if str(item).strip()
    ]
    coverage_priorities = must_answer_questions or [str(current_node.get("goal", "")).strip()]
    coverage_priorities = [item for item in coverage_priorities if item]

    retrieval_targets = [
        item
        for item in extract_list_items(sections.get("Retrieval Targets", ""))
        if item.strip().lower().rstrip("。.") not in {"none", "n/a", "na"}
    ]
    raw_prewrite_verdict = (
        sections.get("Write Readiness", "").strip()
        or sections.get("Prewrite Verdict", "").strip()
        or sections.get("Writing Readiness", "").strip()
        or sections.get("Evidence Sufficiency", "").strip()
    )
    # A declared missing item is a hard contradiction to ready. Keep the gate conservative
    # rather than allowing a formatting or reasoning inconsistency to reach Writer.
    if re.search(r"(?i)\|\s*missing\s*\|", coverage_check):
        raw_prewrite_verdict = "needs_evidence"

    prewrite_verdict = _infer_prewrite_verdict(
        raw_verdict=raw_prewrite_verdict,
        section_brief=section_brief,
        review_note=review_note,
        coverage_priorities=coverage_priorities,
        has_allowed_evidence=bool(candidate_evidence_ids),
        allowed_evidence_count=len(candidate_evidence_ids),
        coverage_check=coverage_check,
        allowed_evidence_ids=candidate_evidence_ids,
    )
    prewrite_ready_to_write = prewrite_verdict == "ready"
    prewrite_needs_baseline_retrieval = prewrite_verdict == "needs_evidence"

    last_written_selected_evidence_ids = unique_preserve_order(
        str(source_id).strip().upper()
        for source_id in section_contract.get("last_written_selected_evidence_ids", [])
        if str(source_id).strip()
    )
    targeted_refresh_requires_rewrite = bool(
        state.get("current_retrieval_mode") == "targeted"
        and str(state.get("draft_sections", {}).get(node_id, "")).strip()
        and selected_evidence_ids
        and selected_evidence_ids != last_written_selected_evidence_ids
    )
    if targeted_refresh_requires_rewrite:
        # A postwrite recovery search changed the usable evidence set.  Rewrite the
        # existing draft once before deciding whether another retrieval round is useful.
        prewrite_ready_to_write = True
        prewrite_needs_baseline_retrieval = False
        retrieval_targets = []

    if prewrite_needs_baseline_retrieval and not retrieval_targets:
        missing_questions: list[str] = []
        for line in extract_list_items(coverage_check):
            if re.search(r"(?i)\|\s*(?:missing|partial)\s*\|", line):
                question = line.split("|", 1)[0].strip(" -")
                if question:
                    missing_questions.append(question)
        retrieval_targets = unique_preserve_order(missing_questions + must_answer_questions)[:3]
    if prewrite_ready_to_write:
        retrieval_targets = []

    node_review_notes = dict(state["node_review_notes"])
    node_review_notes[node_id] = review_note
    node_open_questions = {
        existing_node_id: list(questions)
        for existing_node_id, questions in state["node_open_questions"].items()
    }
    # Preserve Planner's must-answer contract. The Analyst may diagnose coverage,
    # but should not silently replace the node's questions with newly invented priorities.
    node_open_questions[node_id] = must_answer_questions

    section_contracts = {
        existing_node_id: dict(contract)
        for existing_node_id, contract in state["section_contracts"].items()
    }
    updated_contract = dict(section_contract)
    updated_contract["section_brief"] = section_brief
    updated_contract["selected_evidence_ids"] = list(selected_evidence_ids)
    if prewrite_needs_baseline_retrieval and retrieval_targets:
        updated_contract["retrieval_brief"] = "\n".join(f"- {item}" for item in retrieval_targets)
    else:
        updated_contract["retrieval_brief"] = section_brief
    updated_contract["prewrite_completed"] = True
    updated_contract["prewrite_ready_to_write"] = prewrite_ready_to_write
    updated_contract["prewrite_needs_baseline_retrieval"] = prewrite_needs_baseline_retrieval
    updated_contract["targeted_rewrite_required"] = targeted_refresh_requires_rewrite
    if targeted_refresh_requires_rewrite and prewrite_verdict == "needs_evidence":
        updated_contract["evidence_limited"] = True
    section_contracts[node_id] = updated_contract
    extra["prewrite_verdict"] = prewrite_verdict
    extra["retrieval_target_count"] = str(len(retrieval_targets))
    extra["selected_evidence_count"] = str(len(selected_evidence_ids))
    if targeted_refresh_requires_rewrite:
        extra["targeted_refresh_rewrite"] = "true"

    evidence_gaps = []
    if prewrite_needs_baseline_retrieval:
        evidence_gaps = [f"{node_id}: {item}" for item in retrieval_targets]
        if not evidence_gaps:
            evidence_gaps = [
                f"{node_id}: prewrite found that a critical question still lacks direct Evidence."
                if language == "en"
                else f"{node_id}: 写前检查发现关键问题尚缺直接证据。"
            ]

    run_logs = state["run_logs"] + [
        build_node_log(
            node_name="analyst",
            started_at=started_at,
            input_summary=truncate(user_prompt),
            output_summary=f"{node_id} | brief ready",
            status=status,
            extra=extra,
        )
    ]
    _verbose_print(runtime, f"[END] analyst mode=prewrite node={node_id} verdict={prewrite_verdict}")
    return {
        "evidence_gaps": evidence_gaps,
        "section_contracts": section_contracts,
        "node_review_notes": node_review_notes,
        "node_open_questions": node_open_questions,
        "run_logs": run_logs,
    }


