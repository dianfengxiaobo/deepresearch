from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.models.report import RunArtifactIndex
from app.utils.logging import build_node_log
from app.utils.text import unique_preserve_order
from app.utils.language import state_output_language
from app.utils.token_count import build_selected_writer_token_stats

if TYPE_CHECKING:
    from app.graph.builder import GraphRuntime
    from app.graph.state import ReportState


def _verbose_print(runtime: "GraphRuntime", message: str) -> None:
    if runtime.config.verbose_console:
        print(message, flush=True)


def _format_source_id_list(values: list[str]) -> str:
    normalized = [str(value).strip() for value in values if str(value).strip()]
    return ", ".join(normalized) if normalized else "none"


def _format_node_used_evidence_map(node_used_evidence_ids: dict[str, list[str]]) -> str:
    parts: list[str] = []
    for node_id, source_ids in sorted(node_used_evidence_ids.items()):
        normalized_ids = [str(source_id).strip() for source_id in source_ids if str(source_id).strip()]
        if not normalized_ids:
            continue
        parts.append(f"{node_id}: {', '.join(normalized_ids)}")
    return " | ".join(parts) if parts else "none"


def _build_evidence_citation_status_lines(
    state: "ReportState",
    *,
    blocked_node_id: str = "",
    unknown_citation_count: int = 0,
    unauthorized_citation_count: int = 0,
) -> list[str]:
    node_used_evidence_ids = {
        str(node_id).strip(): [str(source_id).strip() for source_id in source_ids if str(source_id).strip()]
        for node_id, source_ids in (state.get("node_used_evidence_ids", {}) or {}).items()
        if str(node_id).strip()
    }
    blocked_contract = dict((state.get("section_contracts", {}) or {}).get(blocked_node_id, {}) or {})
    blocked_allowed = [str(source_id).strip() for source_id in blocked_contract.get("allowed_evidence_ids", []) if str(source_id).strip()]
    blocked_used = [str(source_id).strip() for source_id in node_used_evidence_ids.get(blocked_node_id, []) if str(source_id).strip()]
    citation_validation_errors = [str(item).strip() for item in state.get("citation_validation_errors", []) if str(item).strip()]
    final_reference_source_ids = [str(source_id).strip() for source_id in state.get("final_reference_source_ids", []) if str(source_id).strip()]
    global_used_source_ids = [str(source_id).strip() for source_id in state.get("global_used_source_ids", []) if str(source_id).strip()]
    return [
        "## Evidence/Citation Status",
        f"- evidence_registry count: {len(state.get('evidence_registry', []))}",
        f"- final_reference_source_ids: {_format_source_id_list(final_reference_source_ids)}",
        f"- node_used_evidence_ids: {_format_node_used_evidence_map(node_used_evidence_ids)}",
        f"- citation_validation_errors: {_format_source_id_list(citation_validation_errors)}",
        f"- unknown citation count: {max(0, int(unknown_citation_count))}",
        f"- unauthorized citation count: {max(0, int(unauthorized_citation_count))}",
        f"- blocked node allowed_evidence_ids: {_format_source_id_list(blocked_allowed)}",
        f"- blocked node used_evidence_ids: {_format_source_id_list(blocked_used)}",
        f"- global_used_source_ids: {_format_source_id_list(global_used_source_ids)}",
    ]


def _build_retrieval_diagnostics_lines(state: "ReportState") -> list[str]:
    raw_items = list(state.get("retrieval_diagnostics", []) or [])
    normalized_items: list[dict[str, object]] = []
    for item in raw_items[-8:]:
        if not isinstance(item, dict):
            continue
        try:
            candidate_count = int(item.get("candidate_count", 0) or 0)
        except (TypeError, ValueError):
            candidate_count = 0
        try:
            search_results_count = int(item.get("search_results_count", 0) or 0)
        except (TypeError, ValueError):
            search_results_count = 0
        normalized_items.append(
            {
                "retrieval_mode": str(item.get("retrieval_mode", "")).strip() or "unknown",
                "node_id": str(item.get("node_id", "")).strip() or "unknown",
                "path": str(item.get("path", "")).strip() or "unknown",
                "tool_calls": [str(entry).strip() for entry in item.get("tool_calls", []) if str(entry).strip()],
                "tool_errors": [str(entry).strip() for entry in item.get("tool_errors", []) if str(entry).strip()],
                "candidate_count": candidate_count,
                "selected_candidate_ids": [
                    str(entry).strip() for entry in item.get("selected_candidate_ids", []) if str(entry).strip()
                ],
                "final_json_error": str(item.get("final_json_error", "")).strip(),
                "search_results_count": search_results_count,
                "reasons": [str(entry).strip() for entry in item.get("reasons", []) if str(entry).strip()],
            }
        )
    lines: list[str] = ["## Retrieval Diagnostics"]
    if not normalized_items:
        lines.append("- none")
        return lines
    for idx, item in enumerate(normalized_items, start=1):
        lines.extend(
            [
                (
                    f"- [{idx}] mode={item['retrieval_mode']} node={item['node_id']} path={item['path']} "
                    f"search_results_count={item['search_results_count']} candidate_count={item['candidate_count']}"
                ),
                f"  tool_calls: {', '.join(item['tool_calls']) or 'none'}",
                f"  tool_errors: {', '.join(item['tool_errors']) or 'none'}",
                f"  selected_candidate_ids: {', '.join(item['selected_candidate_ids']) or 'none'}",
                f"  final_json_error: {item['final_json_error'] or 'none'}",
                f"  reasons: {', '.join(item['reasons']) or 'none'}",
            ]
        )
    return lines


def _build_blocked_diagnostic_report(
    state: "ReportState",
    *,
    unknown_citation_count: int = 0,
    unauthorized_citation_count: int = 0,
) -> str:
    blocked_reason = "outline_refinement_status=blocked"
    for log in reversed(state.get("run_logs", [])):
        if log.get("node_name") != "planner":
            continue
        extra = dict(log.get("extra", {}) or {})
        if str(extra.get("outline_gate", "")) != "blocked":
            continue
        blocked_reason = str(extra.get("outline_block_reason", "")).strip() or blocked_reason
        break
    if blocked_reason == "outline_refinement_status=blocked":
        current_node_id = str(state.get("current_node_id") or "").strip()
        current_contract = dict(state.get("section_contracts", {}).get(current_node_id, {}) or {})
        current_recovery_action = str(current_contract.get("recovery_action", "")).strip().lower()
        current_node_status = str(state.get("node_status", {}).get(current_node_id, "")).strip().lower()
        if current_recovery_action == "blocked" or current_node_status == "needs_deepen":
            blocked_reason = (
                str(current_contract.get("postwrite_note", "")).strip()
                or "current_node_blocked_before_drafting"
            )
    outline_titles = [
        str(node.get("title", "")).strip()
        for node in state.get("outline_nodes", [])
        if str(node.get("title", "")).strip()
    ]
    evidence_lines = [
        f"- {entry.get('source_id', 'S?')}: {entry.get('title', 'Untitled')} ({entry.get('url', '')})"
        for entry in state.get("evidence_registry", [])[:20]
    ] or ["- none"]
    gaps = [str(item).strip() for item in state.get("outline_review_gaps", []) if str(item).strip()] or ["none"]
    overlaps = [str(item).strip() for item in state.get("outline_review_overlaps", []) if str(item).strip()] or ["none"]
    warnings = [str(item).strip() for item in state.get("outline_review_warnings", []) if str(item).strip()] or ["none"]
    priorities = [str(item).strip() for item in state.get("outline_refinement_focus", []) if str(item).strip()] or ["none"]
    title_lines = [f"- {title}" for title in outline_titles] or ["- none"]
    blocked_node_id = str(state.get("current_node_id") or "").strip()
    evidence_citation_lines = _build_evidence_citation_status_lines(
        state,
        blocked_node_id=blocked_node_id,
        unknown_citation_count=unknown_citation_count,
        unauthorized_citation_count=unauthorized_citation_count,
    )
    retrieval_diagnostic_lines = _build_retrieval_diagnostics_lines(state)
    return "\n".join(
        [
            f"# Research Report: {state['normalized_query']}",
            "",
            "## Run Status",
            "outline generation blocked before section drafting.",
            "",
            "## Blocked Reason",
            f"- {blocked_reason}",
            f"- review verdict: {state.get('outline_review_verdict', 'unknown')}",
            "",
            "## Current Outline Titles",
            *title_lines,
            "",
            "## Outline Review Notes",
            state.get("outline_review_notes", "") or "none",
            "",
            "## Outline Review Gaps",
            *[f"- {item}" for item in gaps],
            "",
            "## Outline Review Overlaps",
            *[f"- {item}" for item in overlaps],
            "",
            "## Non-blocking Evidence Warnings",
            *[f"- {item}" for item in warnings],
            "",
            "## Outline Refinement Focus",
            *[f"- {item}" for item in priorities],
            "",
            "## Collected Evidence",
            *evidence_lines,
            "",
            *evidence_citation_lines,
            "",
            *retrieval_diagnostic_lines,
            "",
            "## Writer Execution",
            "writer node was not executed because no section draft was generated.",
        ]
    ).strip()


def _latest_postwrite_block_snapshot(state: "ReportState") -> tuple[str, str]:
    for log in reversed(state.get("run_logs", [])):
        if log.get("node_name") != "planner":
            continue
        extra = dict(log.get("extra", {}) or {})
        blocked_node_id = str(extra.get("postwrite_blocked", "")).strip()
        if not blocked_node_id:
            continue
        blocked_reason = str(extra.get("blocked_reason", "")).strip() or "Current node did not pass postwrite review."
        return blocked_node_id, blocked_reason
    return "", ""


def _should_render_partial_blocked_report(state: "ReportState") -> bool:
    if not state.get("draft_sections"):
        return False
    leaf_nodes = [node for node in state.get("outline_nodes", []) if bool(node.get("is_leaf", True))]
    if not leaf_nodes:
        return False
    leaf_node_ids = [str(node.get("node_id", "")).strip() for node in leaf_nodes if str(node.get("node_id", "")).strip()]
    if not leaf_node_ids:
        return False
    locked_node_ids = set(state.get("locked_node_ids", []))
    if len(locked_node_ids.intersection(set(leaf_node_ids))) >= len(leaf_node_ids):
        return False
    blocked_node_id, _ = _latest_postwrite_block_snapshot(state)
    if blocked_node_id:
        return True
    current_node_id = str(state.get("current_node_id") or "").strip()
    if not current_node_id:
        return False
    current_contract = dict(state.get("section_contracts", {}).get(current_node_id, {}) or {})
    recovery_action = str(current_contract.get("recovery_action", "")).strip().lower()
    current_status = str(state.get("node_status", {}).get(current_node_id, "")).strip().lower()
    return recovery_action == "blocked" or current_status == "needs_deepen"


def _build_partial_blocked_diagnostic_report(
    state: "ReportState",
    *,
    unknown_citation_count: int = 0,
    unauthorized_citation_count: int = 0,
) -> str:
    leaf_nodes = [node for node in state.get("outline_nodes", []) if bool(node.get("is_leaf", True))]
    title_by_node_id = {
        str(node.get("node_id", "")).strip(): str(node.get("title", "")).strip() or str(node.get("node_id", "")).strip()
        for node in leaf_nodes
    }
    blocked_node_id, blocked_reason = _latest_postwrite_block_snapshot(state)
    if not blocked_node_id:
        blocked_node_id = str(state.get("current_node_id") or "").strip()
    if not blocked_reason and blocked_node_id:
        blocked_reason = (
            str(state.get("section_contracts", {}).get(blocked_node_id, {}).get("postwrite_note", "")).strip()
            or "Current node did not pass postwrite review."
        )

    generated_draft_ids = sorted(str(node_id).strip() for node_id in state.get("draft_sections", {}).keys() if str(node_id).strip())
    generated_draft_lines = [f"- {node_id}: {title_by_node_id.get(node_id, node_id)}" for node_id in generated_draft_ids] or ["- none"]
    blocked_lines = ["- none"]
    if blocked_node_id:
        blocked_lines = [f"- {blocked_node_id}: {title_by_node_id.get(blocked_node_id, blocked_node_id)}"]
        if blocked_reason:
            blocked_lines.append(f"- reason: {blocked_reason}")

    locked_node_ids = set(str(node_id).strip() for node_id in state.get("locked_node_ids", []))
    unattempted_ids = [
        node_id
        for node_id in title_by_node_id
        if node_id not in generated_draft_ids and node_id not in locked_node_ids
    ]
    unattempted_lines = [f"- {node_id}: {title_by_node_id.get(node_id, node_id)}" for node_id in unattempted_ids] or ["- none"]

    draft_blocks: list[str] = []
    for node_id in generated_draft_ids:
        draft_text = str(state.get("draft_sections", {}).get(node_id, "")).strip() or "(empty draft)"
        draft_blocks.extend(
            [
                f"### {node_id} - {title_by_node_id.get(node_id, node_id)}",
                "",
                draft_text,
                "",
            ]
        )
    if not draft_blocks:
        draft_blocks = ["### Generated Drafts", "", "none", ""]
    evidence_citation_lines = _build_evidence_citation_status_lines(
        state,
        blocked_node_id=blocked_node_id,
        unknown_citation_count=unknown_citation_count,
        unauthorized_citation_count=unauthorized_citation_count,
    )
    retrieval_diagnostic_lines = _build_retrieval_diagnostics_lines(state)

    return "\n".join(
        [
            f"# Research Report: {state['normalized_query']}",
            "",
            "## Run Status",
            "partial diagnostic report (execution blocked before full outline completion).",
            "",
            "## Generated Draft Sections",
            *generated_draft_lines,
            "",
            "## Blocked Node",
            *blocked_lines,
            "",
            "## Unattempted Sections",
            *unattempted_lines,
            "",
            "## Draft Content Snapshot",
            *draft_blocks,
            *evidence_citation_lines,
            "",
            *retrieval_diagnostic_lines,
        ]
    ).strip()


def _strip_writer_artifact_lines(section_body: str) -> str:
    lines = []
    for line in str(section_body).splitlines():
        stripped = line.strip()
        if re.match(r"^(?:Key supporting sources|Supporting sources|Sources used)\s*:", stripped, flags=re.IGNORECASE):
            continue
        lines.append(line)
    cleaned = "\n".join(lines).strip()
    return re.sub(r"\n{3,}", "\n\n", cleaned)


def _clean_report_heading(title: str) -> str:
    original = str(title).strip()
    cleaned = " ".join(original.split())
    cleaned = re.sub(
        r"^执行节点\s*(?:(?:N|n)?\s*\d+|[一二三四五六七八九十百千]+)?\s*[：:、.．)）\-—]*\s*",
        "",
        cleaned,
    )
    cleaned = re.sub(
        "^\u7b2c[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e070-9]+(?:\u90e8\u5206|\u7ae0\u8282|\u7ae0|\u8282|\u7bc7)[\uff1a:\u3001.\uff0e\-\s]*",
        "",
        cleaned,
    )
    cleaned = re.sub(
        "^[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u767e\u5343\u4e070-9]+[\u3001.\uff0e)\uff09\-\s]+",
        "",
        cleaned,
    )
    return cleaned.strip() or original


def _derive_report_title(state: "ReportState") -> str:
    language = state_output_language(state)
    blueprint = dict(state.get("report_blueprint", {}) or {})
    explicit_title = str(
        state.get("report_title")
        or blueprint.get("title")
        or blueprint.get("report_title")
        or ""
    ).strip()
    if explicit_title:
        return _clean_report_heading(explicit_title).rstrip("\u3002.")

    if language == "en":
        return _clean_report_heading(
            str(state.get("user_query") or state.get("normalized_query", "")).strip()
        ).rstrip(".") or "Research Report"

    title = str(state.get("user_query") or state.get("normalized_query", "")).strip()
    title = re.sub(
        "^\u8bf7(?:\u7528\u4e2d\u6587)?(?:\u751f\u6210|\u64b0\u5199|\u63d0\u4f9b).{0,20}?(?:\u4e3b\u9898\u4e3a|\u5173\u4e8e)",
        "",
        title,
    )
    title = re.sub("^\u8bf7?\u57fa\u4e8e[^\uff0c,\u3002.]{2,40}[\uff0c,]", "", title)
    title = re.sub("^\u57fa\u4e8e\u516c\u5f00\u8d44\u6599\u4e0e\u6743\u5a01\u6570\u636e[\uff0c,]", "", title)
    title = re.sub("^(?:\u8bf7)?(?:\u6536\u96c6\u6574\u7406|\u7cfb\u7edf\u68b3\u7406|\u6574\u7406|\u7814\u7a76|\u5206\u6790)(?:\u76ee\u524d|\u5f53\u524d)?", "", title)
    title = title.replace("9\u9636\u5c42", "\u4e5d\u9636\u5c42")
    title = title.replace("\u6709\u54ea\u4e9b\u7279\u70b9\u3001\u5b9e\u9645\u4e2d\u4ea7\u4eba\u6570\u3001\u8d22\u529b\u7b49", "\u89c4\u6a21\u4e0e\u8d22\u529b")
    title = title.replace("\u6709\u54ea\u4e9b\u7279\u70b9\uff0c\u5b9e\u9645\u4e2d\u4ea7\u4eba\u6570\uff0c\u8d22\u529b\u7b49\u7b49", "\u89c4\u6a21\u4e0e\u8d22\u529b")
    title = re.sub("[\uff08(][^\uff08\uff09()]{1,60}[\uff09)]", "", title)
    title = title.replace("\u5e94\u7528\u73b0\u72b6", "\u5e94\u7528")
    title = title.replace("\u4ee5\u53ca", "\u4e0e")
    title = title.replace("\u8bc1\u636e\u8d28\u91cf\u53ca", "\u8bc1\u636e\u8d28\u91cf\u4e0e")
    title = re.sub("\u7684(?:\u7cfb\u7edf\u6027|\u7cfb\u7edf|\u7b80\u660e)?(?:\u7efc\u8ff0|\u56de\u987e|\u62a5\u544a)[\u3002.]?$", "", title)
    title = re.sub("[\u3002\uff1b;].*$", "", title).strip(" \uff1a:\uff0c,\u3002.")
    title = _clean_report_heading(title)
    if len(title) > 52:
        title = re.split("[\uff0c,\uff1b;\u3002.]", title, maxsplit=1)[0].strip() or title[:52].strip()
    return title.rstrip("\u3002.") or "\u7814\u7a76\u62a5\u544a"


def _strip_leading_section_headings(section_body: str, section_title: str) -> str:
    lines = str(section_body).splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    removed = False
    while lines and re.match(r"^#{1,6}\s+", lines[0].strip()):
        lines.pop(0)
        removed = True
        while lines and not lines[0].strip():
            lines.pop(0)
    cleaned = "\n".join(lines).strip()
    return cleaned if removed else str(section_body).strip()

def _retrieval_usage_summary(state: "ReportState") -> dict[str, int]:
    keys = (
        "tavily_call_count",
        "jina_call_count",
        "pubmed_call_count",
        "outline_global_retrieval_count",
        "baseline_retrieval_count",
        "targeted_retrieval_count",
    )
    raw = dict(state.get("retrieval_usage_summary", {}) or {})
    summary: dict[str, int] = {}
    for key in keys:
        try:
            summary[key] = max(0, int(raw.get(key, 0)))
        except (TypeError, ValueError):
            summary[key] = 0
    return summary


def run_postprocessor(state: "ReportState", runtime: "GraphRuntime") -> dict:
    started_at = datetime.now(timezone.utc)
    _verbose_print(runtime, "[START] postprocessor")
    if not state["draft_sections"]:
        _verbose_print(runtime, "[POSTPROCESSOR-WARN] no drafts generated")
    citation_manager = runtime.tool_registry.get("citation_manager")
    language = state_output_language(state)
    renderer = runtime.tool_registry.get("report_renderer")

    registry_source_ids = unique_preserve_order(
        [str(entry.get("source_id", "")).strip() for entry in state["evidence_registry"] if str(entry.get("source_id", "")).strip()]
    )
    registry_source_id_set = set(registry_source_ids)
    ledger = dict(state.get("evidence_master_ledger", {}))
    master_source_ids = unique_preserve_order(
        [str(source_id).strip() for source_id in ledger.get("master_source_ids", []) if str(source_id).strip()]
    ) or registry_source_ids
    master_source_id_set = set(master_source_ids)
    node_allowed_evidence_ids = {
        node_id: unique_preserve_order([str(source_id).strip() for source_id in source_ids if str(source_id).strip()])
        for node_id, source_ids in (ledger.get("node_allowed_evidence_ids") or {}).items()
    }
    citation_validation_errors = unique_preserve_order(list(state.get("citation_validation_errors", [])))
    node_used_evidence_ids = {
        node_id: unique_preserve_order([str(source_id).strip() for source_id in source_ids if str(source_id).strip()])
        for node_id, source_ids in state.get("node_used_evidence_ids", {}).items()
    }
    node_citation_trace = {
        node_id: unique_preserve_order([str(source_id).strip() for source_id in source_ids if str(source_id).strip()])
        for node_id, source_ids in state.get("node_citation_trace", {}).items()
    }
    removed_unknown_citations: list[str] = []
    removed_unauthorized_citations: list[str] = []
    locked_node_ids = set(str(node_id).strip() for node_id in state.get("locked_node_ids", []) if str(node_id).strip())
    blocked_node_ids = set(str(node_id).strip() for node_id in state.get("blocked_node_ids", []) if str(node_id).strip())
    section_status_validation_issues: list[str] = []
    for node_id in sorted(locked_node_ids):
        verdict = str((state.get("section_contracts", {}).get(node_id, {}) or {}).get("postwrite_verdict", "pending")).strip().lower()
        if verdict in {"fail", "invalid"}:
            section_status_validation_issues.append(
                f"illegal locked section with unresolved postwrite verdict: {node_id}:{verdict}"
            )
    for node_id in sorted(blocked_node_ids):
        if not str(state.get("draft_sections", {}).get(node_id, "")).strip():
            section_status_validation_issues.append(
                f"blocked section has no retained draft: {node_id}"
            )

    def _sanitize_node_section_citations(node_id: str, section_body: str) -> str:
        raw_source_ids = unique_preserve_order(citation_manager.extract_source_ids(section_body))
        node_citation_trace[node_id] = raw_source_ids
        allowed_ids = unique_preserve_order(
            node_allowed_evidence_ids.get(node_id)
            or [
                str(source_id).strip()
                for source_id in state["node_evidence_map"].get(node_id, [])
                if str(source_id).strip()
            ]
        )
        allowed_set = set(allowed_ids)
        unknown_ids = [source_id for source_id in raw_source_ids if source_id not in master_source_id_set]
        unauthorized_ids = [
            source_id
            for source_id in raw_source_ids
            if source_id in master_source_id_set and source_id not in allowed_set
        ]
        for source_id in unknown_ids:
            citation_validation_errors.append(
                f"postprocessor[{node_id}] unknown source citation removed: {source_id}"
            )
        for source_id in unauthorized_ids:
            citation_validation_errors.append(
                f"postprocessor[{node_id}] unauthorized source citation removed: {source_id}"
            )
        removed_unknown_citations.extend(unknown_ids)
        removed_unauthorized_citations.extend(unauthorized_ids)
        authorized_for_node = [source_id for source_id in allowed_ids if source_id in master_source_id_set]
        cleaned_body = citation_manager.normalize_inline_citations(section_body, authorized_for_node)
        node_used_evidence_ids[node_id] = citation_manager.extract_source_ids(cleaned_body)
        return cleaned_body

    current_node_id = str(state.get("current_node_id") or "").strip()
    current_contract = dict(state.get("section_contracts", {}).get(current_node_id, {}) or {})
    current_recovery_action = str(current_contract.get("recovery_action", "")).strip().lower()
    current_node_status = str(state.get("node_status", {}).get(current_node_id, "")).strip().lower()
    report_title = _derive_report_title(state)
    body_parts = [f"# {report_title}", ""]
    included_draft_node_ids: list[str] = []
    if state["outline_nodes"]:
        ordered_nodes = sorted(
            state["outline_nodes"],
            key=lambda node: (
                int(node.get("order", 0)),
                int(node.get("depth", 1)),
                str(node.get("node_id", "")),
            ),
        )
        nodes_by_id = {node["node_id"]: node for node in ordered_nodes}
        root_nodes = [node for node in ordered_nodes if not bool(node.get("is_leaf", True))]
        leaf_nodes = [node for node in ordered_nodes if bool(node.get("is_leaf", True))]
        drafted_node_ids = set(state.get("draft_sections", {}).keys())
        if root_nodes:
            for root_node in root_nodes:
                child_ids = list(root_node.get("children_ids", []))
                child_nodes = [nodes_by_id[child_id] for child_id in child_ids if child_id in nodes_by_id]
                if not child_nodes:
                    child_nodes = [node for node in leaf_nodes if node.get("parent_id") == root_node["node_id"]]
                child_nodes = [
                    node
                    for node in child_nodes
                    if node.get("node_id") in drafted_node_ids
                    and str(state.get("draft_sections", {}).get(node.get("node_id"), "")).strip()
                ]
                if not child_nodes:
                    continue
                root_title = _clean_report_heading(root_node["title"])
                body_parts.append(f"## {root_title}")
                body_parts.append("")
                for child_node in child_nodes:
                    section_body = state["draft_sections"].get(child_node["node_id"], "")
                    if not str(section_body).strip():
                        continue
                    included_draft_node_ids.append(str(child_node["node_id"]))
                    section_body = _sanitize_node_section_citations(child_node["node_id"], section_body)
                    section_body = _strip_leading_section_headings(section_body, child_node["title"])
                    section_body = _strip_writer_artifact_lines(section_body)
                    if len(child_nodes) > 1:
                        body_parts.append(f"### {_clean_report_heading(child_node['title'])}")
                        body_parts.append("")
                    body_parts.append(section_body)
                    body_parts.append("")
        else:
            ordered_sections = [
                (node["node_id"], node["title"])
                for node in leaf_nodes
                if node.get("node_id") in drafted_node_ids
            ]
            for node_id, section_title in ordered_sections:
                section_body = state["draft_sections"].get(node_id, "")
                if not str(section_body).strip():
                    continue
                included_draft_node_ids.append(str(node_id))
                section_body = _sanitize_node_section_citations(node_id, section_body)
                section_body = _strip_leading_section_headings(section_body, section_title)
                section_body = _strip_writer_artifact_lines(section_body)
                body_parts.append(f"## {_clean_report_heading(section_title)}")
                body_parts.append("")
                body_parts.append(section_body)
                body_parts.append("")
    draft_markdown = "\n".join(body_parts).strip()
    unknown_citations = citation_manager.unknown_source_ids(draft_markdown, state["evidence_registry"])
    if unknown_citations:
        for source_id in unknown_citations:
            citation_validation_errors.append(f"postprocessor unknown citation in draft body: {source_id}")

    authorized_source_ids = unique_preserve_order(
        source_id
        for node_id in state.get("leaf_node_ids", [])
        for source_id in node_used_evidence_ids.get(node_id, [])
    )
    if not authorized_source_ids:
        authorized_source_ids = unique_preserve_order(
            source_id
            for source_ids in node_used_evidence_ids.values()
            for source_id in source_ids
        )
    normalized_markdown = citation_manager.normalize_inline_citations(draft_markdown, authorized_source_ids)
    used_sources = citation_manager.extract_source_ids(normalized_markdown)
    source_number_map = citation_manager.build_source_number_map(used_sources)
    citation_validation_errors.extend(citation_manager.validate_numbering_map(source_number_map))
    if len(source_number_map) != len(set(source_number_map.values())):
        citation_validation_errors.append("postprocessor duplicate citation numbering detected for used sources.")
    if any(source_id not in source_number_map for source_id in used_sources):
        citation_validation_errors.append("postprocessor found used source without citation number mapping.")
    unresolved_master_sources = [source_id for source_id in used_sources if source_id not in master_source_id_set]
    if unresolved_master_sources:
        for source_id in unresolved_master_sources:
            citation_validation_errors.append(
                f"postprocessor citation not found in evidence master ledger: {source_id}"
            )
    normalized_markdown = citation_manager.normalize_numbered_citations(normalized_markdown, source_number_map)
    references_block = citation_manager.build_numbered_references(
        state["evidence_registry"],
        source_number_map,
        used_sources,
        language=language,
    )
    unused_reference_sources = [source_id for source_id in source_number_map if source_id not in set(used_sources)]
    if unused_reference_sources:
        citation_validation_errors.append(
            "postprocessor found reference entries that are not cited in body: "
            + ",".join(unused_reference_sources)
        )
    final_markdown = f"{normalized_markdown}\n\n{references_block}\n"
    for finding in citation_manager.find_malformed_citation_markers(final_markdown, final=True):
        citation_validation_errors.append(f"postprocessor malformed final citation marker: {finding}")

    final_reference_source_ids = [source_id for source_id in used_sources if source_id in registry_source_id_set]
    global_used_source_ids = unique_preserve_order(
        list(state.get("global_used_source_ids", []))
        + list(ledger.get("global_used_source_ids", []))
        + final_reference_source_ids
    )
    evidence_usage_summary = {
        "master_source_count": len(master_source_ids),
        "used_source_count": len(final_reference_source_ids),
        "unused_master_source_count": len([source_id for source_id in master_source_ids if source_id not in final_reference_source_ids]),
        "node_used_counts": {
            node_id: len(source_ids)
            for node_id, source_ids in node_used_evidence_ids.items()
        },
        "unknown_citation_count": len(unique_preserve_order(removed_unknown_citations + unknown_citations)),
        "unauthorized_citation_count": len(unique_preserve_order(removed_unauthorized_citations)),
        "validation_error_count": len(unique_preserve_order(citation_validation_errors)),
        "blocked_node_count": len(blocked_node_ids),
        "section_status_validation_error_count": len(section_status_validation_issues),
    }
    citation_validation_errors = unique_preserve_order(citation_validation_errors)
    ledger["node_used_evidence_ids"] = {
        node_id: unique_preserve_order([source_id for source_id in source_ids if source_id in master_source_id_set])
        for node_id, source_ids in node_used_evidence_ids.items()
    }
    ledger["global_used_source_ids"] = [
        source_id for source_id in global_used_source_ids if source_id in master_source_id_set
    ]
    ledger["node_citation_trace"] = {
        node_id: unique_preserve_order([source_id for source_id in source_ids if source_id in master_source_id_set])
        for node_id, source_ids in node_citation_trace.items()
    }

    final_report_path = runtime.run_dir / "final_report.md"
    run_summary_path = runtime.run_dir / "run_summary.md"
    evidence_registry_path = runtime.run_dir / "evidence_registry.json"
    final_report_metrics_path = runtime.run_dir / "final_report_metrics.json"

    renderer.render_markdown(final_markdown, final_report_path)
    evidence_registry_path.write_text(json.dumps(state["evidence_registry"], indent=2), encoding="utf-8")
    node_titles = {
        str(node.get("node_id", "")): str(node.get("title", ""))
        for node in state.get("outline_nodes", [])
        if str(node.get("node_id", "")).strip()
    }
    final_report_token_stats = build_selected_writer_token_stats(
        draft_sections=state.get("draft_sections", {}),
        writer_token_usage_by_node=state.get("writer_token_usage_by_node", {}),
        included_node_ids=included_draft_node_ids,
        node_titles=node_titles,
    )
    final_report_metrics_path.write_text(
        json.dumps(final_report_token_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    retrieval_usage = _retrieval_usage_summary(state)

    run_summary = (
        f"# Run Summary\n\n"
        f"- Query: {state['user_query']}\n"
        f"- Normalized query: {state['normalized_query']}\n"
        f"- Evidence items: {len(state['evidence_registry'])}\n"
        f"- Retrieval rounds: {state['iteration_count']}\n"
        f"- Remaining evidence gaps: {', '.join(state['evidence_gaps']) or 'none'}\n"
        f"- Unknown citations removed: {', '.join(unique_preserve_order(removed_unknown_citations + unknown_citations)) or 'none'}\n"
        f"- Unauthorized citations removed: {', '.join(unique_preserve_order(removed_unauthorized_citations)) or 'none'}\n"
        f"- Global used sources: {', '.join(final_reference_source_ids) or 'none'}\n"
        f"- Citation validation errors: {len(citation_validation_errors)}\n"
        f"- tavily_call_count: {retrieval_usage['tavily_call_count']}\n"
        f"- pubmed_call_count: {retrieval_usage['pubmed_call_count']}\n"
        f"- outline_global_retrieval_count: {retrieval_usage['outline_global_retrieval_count']}\n"
        f"- baseline_retrieval_count: {retrieval_usage['baseline_retrieval_count']}\n"
        f"- targeted_retrieval_count: {retrieval_usage['targeted_retrieval_count']}\n"
        f"- final_selected_writer_tokens: {int((final_report_token_stats.get('total', {}) or {}).get('token_count', 0) or 0)}\n"
        f"- final_selected_writer_token_method: {(final_report_token_stats.get('total', {}) or {}).get('method', 'unknown')}\n"
        f"- final_selected_writer_tokens_estimated_for_report: {bool((final_report_token_stats.get('total', {}) or {}).get('estimated', True))}\n"
        f"- all_writer_completion_tokens: {int((final_report_token_stats.get('writer_generation', {}) or {}).get('all_writer_completion_tokens', 0) or 0)}\n"
        f"- discarded_writer_completion_tokens: {int((final_report_token_stats.get('writer_generation', {}) or {}).get('discarded_writer_completion_tokens', 0) or 0)}\n"
        f"- locked_node_ids: {', '.join(sorted(locked_node_ids)) or 'none'}\n"
        f"- blocked_node_ids: {', '.join(sorted(blocked_node_ids)) or 'none'}\n"
        f"- blocked_drafts_retained: {', '.join(sorted(node_id for node_id in blocked_node_ids if str(state.get('draft_sections', {}).get(node_id, '')).strip())) or 'none'}\n"
        f"- section_status_validation_issues: {' | '.join(section_status_validation_issues) or 'none'}\n"
        f"- Provider snapshot: {json.dumps(state['provider_config'])}\n\n"
        "## Node Logs\n\n"
        + "\n".join(
            f"- {log['node_name']}: {log['duration_ms']} ms | {log['output_summary']}"
            for log in state["run_logs"]
        )
        + "\n"
    )
    run_summary_path.write_text(run_summary, encoding="utf-8")

    artifact_index = RunArtifactIndex(
        final_report=str(final_report_path),
        run_summary=str(run_summary_path),
        evidence_registry=str(evidence_registry_path),
        final_report_metrics=str(final_report_metrics_path),
        outline_history_manifest=str(
            (state.get("outline_history_artifacts", {}) or {}).get("manifest", "")
        ),
    )

    run_logs = state["run_logs"] + [
        build_node_log(
            node_name="postprocessor",
            started_at=started_at,
            input_summary=f"{len(state['draft_sections'])} section drafts",
            output_summary=f"final_report.md + {len(used_sources)} cited source(s)",
            extra={
                "blocked_node_ids": ",".join(sorted(blocked_node_ids)) or "none",
                "blocked_drafts_retained": str(len([node_id for node_id in blocked_node_ids if str(state.get("draft_sections", {}).get(node_id, "")).strip()])),
                "section_status_validation_issues": " | ".join(section_status_validation_issues) or "none",
            },
        )
    ]
    _verbose_print(runtime, f"[END] postprocessor final_report=\"{final_report_path}\"")
    return {
        "final_markdown": final_markdown,
        "final_report_artifacts": artifact_index.model_dump(),
        "final_report_token_stats": final_report_token_stats,
        "node_used_evidence_ids": node_used_evidence_ids,
        "global_used_source_ids": global_used_source_ids,
        "node_citation_trace": node_citation_trace,
        "citation_validation_errors": citation_validation_errors,
        "evidence_usage_summary": evidence_usage_summary,
        "final_reference_source_ids": final_reference_source_ids,
        "citation_numbering_map": source_number_map,
        "evidence_master_ledger": ledger,
        "run_logs": run_logs,
    }

