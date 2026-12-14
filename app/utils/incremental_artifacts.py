from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.utils.language import state_output_language


def _safe_filename(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return normalized.strip("._") or "node"


def _ordered_outline_nodes(state: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = list(state.get("outline_nodes", []) or [])
    nodes_by_id = {
        str(node.get("node_id", "")): node
        for node in nodes
        if str(node.get("node_id", "")).strip()
    }
    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    blueprint = state.get("report_blueprint", {}) or {}
    for section in blueprint.get("top_level_sections", []) or []:
        section_id = str(section.get("node_id", "")).strip()
        if section_id in nodes_by_id and section_id not in seen:
            ordered.append(nodes_by_id[section_id])
            seen.add(section_id)
        execution_node_ids = section.get("execution_node_ids", []) or []
        root_children = nodes_by_id.get(section_id, {}).get("children_ids", []) if section_id in nodes_by_id else []
        for child_id in list(execution_node_ids) + list(root_children):
            child_id = str(child_id).strip()
            if child_id in nodes_by_id and child_id not in seen:
                ordered.append(nodes_by_id[child_id])
                seen.add(child_id)
    remaining = sorted(
        [node for node in nodes if str(node.get("node_id", "")).strip() not in seen],
        key=lambda node: (
            int(node.get("order", 0) or 0),
            int(node.get("depth", 1) or 1),
            str(node.get("node_id", "")),
        ),
    )
    return ordered + remaining


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_outline_snapshot(run_dir: Path, state: dict[str, Any]) -> None:
    if not state.get("outline_nodes"):
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "outline_state.json", state)
    _write_json(run_dir / "evidence_registry.json", state.get("evidence_registry", []))

    blueprint = state.get("report_blueprint", {}) or {}
    language = state_output_language(state)
    if language == "en":
        labels = {
            "outline": "# Outline", "query": "Query", "normalized": "Normalized Query",
            "status": "Status", "next": "Planner Next Action", "verdict": "Review Verdict",
            "version": "Outline Version", "evidence_count": "Evidence Count",
            "thesis": "## Global Thesis", "spine": "## Report Spine", "sections": "## Section Outline",
            "search_goal": "Search Goal", "question": "Must Answer", "gaps": "## Review Gaps",
            "overlaps": "## Overlap Risks", "warnings": "## Non-blocking Evidence Warnings",
            "none": "None.", "none_bullet": "- none",
        }
    else:
        labels = {
            "outline": "# 大纲", "query": "题目", "normalized": "规范化题目", "status": "状态",
            "next": "Planner 下一步", "verdict": "评审结论", "version": "大纲版本", "evidence_count": "证据数量",
            "thesis": "## 总论点", "spine": "## 报告主线", "sections": "## 章节大纲",
            "search_goal": "检索目标", "question": "必须回答", "gaps": "## 评审缺口",
            "overlaps": "## 重复风险", "warnings": "## 非阻塞证据提醒", "none": "暂无。", "none_bullet": "- 无",
        }
    lines = [
        labels["outline"],
        "",
        f"- {labels['query']}: {state.get('user_query', '')}",
        f"- {labels['normalized']}: {state.get('normalized_query', '')}",
        f"- {labels['status']}: {state.get('outline_refinement_status', 'unknown')}",
        f"- {labels['next']}: {state.get('outline_planner_action', 'unknown')}",
        f"- {labels['verdict']}: {state.get('outline_review_verdict', 'unknown')}",
        f"- {labels['version']}: {state.get('outline_version', 0)}",
        f"- {labels['evidence_count']}: {len(state.get('evidence_registry', []) or [])}",
        "",
        labels["thesis"],
        "",
        str(blueprint.get("global_thesis", "")).strip() or labels["none"],
        "",
        labels["spine"],
        "",
        str(blueprint.get("report_spine", "")).strip() or labels["none"],
        "",
        labels["sections"],
        "",
    ]
    for node in _ordered_outline_nodes(state):
        indent = "  " * max(0, int(node.get("depth", 1) or 1) - 1)
        title = str(node.get("title", "Untitled")).strip()
        goal = str(node.get("goal", "")).strip()
        node_id = str(node.get("node_id", "")).strip()
        evidence_ids = [str(item).strip() for item in node.get("bound_evidence_ids", []) if str(item).strip()]
        evidence_label = ", ".join(
            f"E{match.group(1)}" if (match := re.fullmatch(r"S(\d+)", source_id, flags=re.IGNORECASE)) else source_id
            for source_id in evidence_ids
        ) or "None"
        if language == "en":
            lines.append(f"{indent}- [{node_id}] {title}: {goal} (Evidence: {evidence_label})")
        else:
            lines.append(f"{indent}- [{node_id}] {title}：{goal}（Evidence: {evidence_label}）")
        for search_goal in node.get("search_goals", []) or []:
            lines.append(f"{indent}  - {labels['search_goal']}: {search_goal}")
        for question in node.get("open_questions", []) or []:
            lines.append(f"{indent}  - {labels['question']}: {question}")
    lines.extend(["", labels["gaps"], ""])
    gaps = state.get("outline_review_gaps", []) or []
    lines.extend([f"- {item}" for item in gaps] or [labels["none_bullet"]])
    lines.extend(["", labels["overlaps"], ""])
    overlaps = state.get("outline_review_overlaps", []) or []
    lines.extend([f"- {item}" for item in overlaps] or [labels["none_bullet"]])
    lines.extend(["", labels["warnings"], ""])
    warnings = state.get("outline_review_warnings", []) or []
    lines.extend([f"- {item}" for item in warnings] or [labels["none_bullet"]])
    (run_dir / "outline.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_checkpoint_snapshot(run_dir: Path, state: dict[str, Any]) -> None:
    _write_json(run_dir / "checkpoint_state.json", state)
    _write_json(run_dir / "evidence_registry.json", state.get("evidence_registry", []))
    status = {
        "output_language": state_output_language(state),
        "outline_ready": bool(state.get("outline_ready", False)),
        "current_node_id": state.get("current_node_id"),
        "locked_node_ids": state.get("locked_node_ids", []),
        "blocked_node_ids": state.get("blocked_node_ids", []),
        "node_status": state.get("node_status", {}),
        "section_contracts": state.get("section_contracts", {}),
        "retrieval_usage_summary": state.get("retrieval_usage_summary", {}),
    }
    _write_json(run_dir / "section_status.json", status)


def write_draft_snapshot(run_dir: Path, state: dict[str, Any], node_id: str) -> None:
    node_id = str(node_id).strip()
    if not node_id:
        return
    draft = str((state.get("draft_sections", {}) or {}).get(node_id, "")).strip()
    if not draft:
        return
    section_contract = (state.get("section_contracts", {}) or {}).get(node_id, {}) or {}
    title = str(section_contract.get("section_title", "")).strip() or node_id
    draft_dir = run_dir / "draft_sections"
    draft_dir.mkdir(parents=True, exist_ok=True)
    (draft_dir / f"{_safe_filename(node_id)}.md").write_text(
        f"# {title}\n\n{draft}\n",
        encoding="utf-8",
    )
    partial_parts: list[str] = [f"# {state.get('normalized_query', state.get('user_query', ''))}", ""]
    nodes_by_id = {
        str(node.get("node_id", "")): node
        for node in _ordered_outline_nodes(state)
        if str(node.get("node_id", "")).strip()
    }
    for current_id, current_draft in (state.get("draft_sections", {}) or {}).items():
        current_id = str(current_id).strip()
        current_draft = str(current_draft).strip()
        if not current_id or not current_draft:
            continue
        node = nodes_by_id.get(current_id, {})
        current_title = str(node.get("title", "")).strip() or current_id
        partial_parts.extend([f"## {current_title}", "", current_draft, ""])
    (run_dir / "partial_report.md").write_text(
        "\n".join(partial_parts).rstrip() + "\n",
        encoding="utf-8",
    )


def persist_incremental_state(run_dir: Path, state: dict[str, Any], *, node_id: str | None = None) -> None:
    if bool(state.get("outline_ready", False)) or state.get("outline_nodes"):
        write_outline_snapshot(run_dir, state)
    write_checkpoint_snapshot(run_dir, state)
    if node_id:
        write_draft_snapshot(run_dir, state, node_id)
