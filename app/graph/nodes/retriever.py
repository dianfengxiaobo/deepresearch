from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from functools import partial
from datetime import datetime, timezone
from urllib.parse import urlparse
from typing import TYPE_CHECKING, Any

from app.llm.base import LLMToolNotSupportedError
from app.models.evidence import EvidenceRegistry
from app.tools.jina_live import JinaReaderTool
from app.tools.tavily_live import TavilyExtractTool
from app.tools.search import should_use_medical_tools
from app.utils.incremental_artifacts import persist_incremental_state
from app.utils.logging import build_node_log, truncate
from app.utils.outline_retrieval_history import format_node_query_history, format_outline_query_history
from app.utils.text import load_prompt, tokenize, unique_preserve_order
from app.utils.language import state_output_language

if TYPE_CHECKING:
    from app.graph.builder import GraphRuntime
    from app.graph.state import ReportState


def _run_parallel_ordered(operations: list[Any], *, max_workers: int) -> list[Any]:
    """Run independent one-page operations concurrently while preserving input order."""
    if not operations:
        return []
    worker_count = max(1, min(5, int(max_workers), len(operations)))
    if worker_count == 1:
        return [operation() for operation in operations]
    results: list[Any] = [None] * len(operations)
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="candidate-page") as executor:
        future_to_index = {}
        for index, operation in enumerate(operations):
            context = copy_context()
            future_to_index[executor.submit(context.run, operation)] = index
        for future in as_completed(future_to_index):
            results[future_to_index[future]] = future.result()
    return results


def _verbose_print(runtime: "GraphRuntime", message: str) -> None:
    if runtime.config.verbose_console:
        print(message, flush=True)


def _tool_mode_available(runtime: "GraphRuntime") -> bool:
    tool_specs = runtime.tool_registry.list_tool_specs(list(_TOOL_MODE_TOOL_NAMES))
    spec_names = {
        str(spec.get("function", {}).get("name", "")).strip()
        for spec in tool_specs
        if isinstance(spec, dict)
    }
    return spec_names == set(_TOOL_MODE_TOOL_NAMES)


def _get_current_node(state: "ReportState") -> dict:
    current_node_id = state["current_node_id"]
    if not current_node_id:
        raise ValueError("retriever requires current_node_id and will not fall back to global retrieval.")
    for node in state["outline_nodes"]:
        if node["node_id"] == current_node_id:
            return node
    raise ValueError(f"retriever could not find outline node '{current_node_id}'.")


def _get_section_contract(state: "ReportState", current_node: dict) -> dict:
    node_id = current_node["node_id"]
    return state["section_contracts"].get(
        node_id,
        {
            "node_id": node_id,
            "section_title": current_node["title"],
            "section_goal": current_node["goal"],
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
        },
    )


def _sanitize_retrieval_mode(value: str | None) -> str:
    if value == "targeted":
        return "targeted"
    if value == "outline_global":
        return "outline_global"
    return "baseline"


def normalize_url(url: str) -> str:
    return str(url).strip().lower().rstrip("/")

_OUTLINE_QUERY_REGENERATION_RETRIES = 3
_OUTLINE_SEARCH_RESULTS_PER_QUERY = 10

_TEXT_CACHE_DIRNAME = "evidence_text_cache"
_TEXT_CACHE_MANIFEST = "manifest.json"
_TEXT_CACHE_LOCK = threading.RLock()


def _evidence_text_cache_key(url: str) -> str:
    normalized = normalize_url(url)
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _evidence_text_cache_relpath(cache_key: str) -> str:
    return f"{_TEXT_CACHE_DIRNAME}/{cache_key}.txt"


def _load_evidence_text_cache_manifest(cache_dir) -> dict[str, Any]:
    manifest_path = cache_dir / _TEXT_CACHE_MANIFEST
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _write_evidence_text_cache_manifest(cache_dir, manifest: dict[str, Any]) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / _TEXT_CACHE_MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        return


def _read_evidence_text_cache(runtime: "GraphRuntime", url: str) -> dict[str, Any]:
    # Page content persistence is opt-in and is not used as an implicit cache.
    del runtime, url
    return {}


def _write_evidence_text_cache(
    runtime: "GraphRuntime",
    *,
    url: str,
    text: str,
    source: str,
    query: str,
    candidate_id: str,
    outline_round: int,
) -> dict[str, Any]:
    if not bool(runtime.config.save_retrieved_page_content):
        return {}
    cache_text = str(text).strip()
    if not cache_text:
        return {}
    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "_", candidate_id).strip("_") or "page"
    digest = hashlib.sha256(str(url).encode("utf-8")).hexdigest()[:12]
    relpath = f"retrieved_pages/round_{max(0, int(outline_round)):02d}/{safe_id}_{digest}.txt"
    path = runtime.run_dir / relpath
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(cache_text, encoding="utf-8")
    except OSError as exc:
        if runtime.experiment is not None:
            runtime.experiment.warn("retrieved_page_save", str(exc), {"candidate_id": candidate_id})
        return {}
    return {
        "cache_key": digest,
        "cache_path": relpath,
        "text_cache_chars": len(cache_text),
        "text_cache_source": str(source),
        "text_cache_query": str(query),
    }


def _persist_page_read_records(runtime: "GraphRuntime", records: list[dict[str, Any]]) -> None:
    for record in records:
        payload = dict(record)
        payload.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        if runtime.experiment is not None:
            runtime.experiment.record_page_read(payload)
            continue
        path = runtime.run_dir / "experiment" / "page_reads.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with _TEXT_CACHE_LOCK:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"run_id": runtime.run_dir.name, "task_id": runtime.run_dir.name, **payload}, ensure_ascii=False) + "\n")

def _attach_evidence_text_cache_metadata(
    raw_metadata: dict[str, Any],
    cache_payload: dict[str, Any],
    *,
    status: str,
) -> None:
    if not cache_payload:
        return
    raw_metadata["text_cache_status"] = status
    raw_metadata["text_cache_key"] = str(cache_payload.get("cache_key", ""))
    raw_metadata["text_cache_path"] = str(cache_payload.get("cache_path", ""))
    raw_metadata["text_cache_chars"] = int(cache_payload.get("text_cache_chars", 0) or 0)
    raw_metadata["text_cache_source"] = str(cache_payload.get("text_cache_source", ""))
    query = str(cache_payload.get("text_cache_query", "")).strip()
    if query:
        raw_metadata["text_cache_query"] = query

def _empty_node_retrieval_memory_entry() -> dict[str, list[str]]:
    return {
        "hydrated_success_urls": [],
        "hydrated_failed_urls": [],
        "final_admit_false_urls": [],
        "admitted_urls": [],
        "hydrated_success_intents": [],
        "hydrated_failed_intents": [],
        "final_admit_false_intents": [],
        "admitted_intents": [],
    }


def _coerce_node_retrieval_memory_entry(value: Any) -> dict[str, list[str]]:
    entry = _empty_node_retrieval_memory_entry()
    if not isinstance(value, dict):
        return entry
    for key in entry:
        raw_items = value.get(key, [])
        if not isinstance(raw_items, list):
            continue
        normalized: list[str] = []
        for item in raw_items:
            if key.endswith("_urls"):
                normalized_value = normalize_url(str(item))
            else:
                normalized_value = str(item).strip()
            if normalized_value:
                normalized.append(normalized_value)
        entry[key] = unique_preserve_order(normalized)
    return entry


def _resolve_section_brief(section_contract: dict, retrieval_mode: str) -> str:
    if retrieval_mode == "targeted":
        return (
            str(section_contract.get("retrieval_brief", "")).strip()
            or str(section_contract.get("section_brief", "")).strip()
        )
    return str(section_contract.get("section_brief", "")).strip()


def _contextualize_queries(
    *,
    state: "ReportState",
    current_node: dict,
    query_intents: list[str],
) -> list[str]:
    # The model returns final search strings; all context is already in its prompt.
    # Appending that context again made queries long, repetitive, and ineffective.
    del state, current_node
    return unique_preserve_order(query_intents)



def _outline_global_goals(state: "ReportState") -> list[str]:
    blueprint = state.get("report_blueprint") or {}
    goals: list[str] = []
    global_thesis = str(blueprint.get("global_thesis", "")).strip()
    report_spine = str(blueprint.get("report_spine", "")).strip()
    if global_thesis:
        goals.append(global_thesis)
    if report_spine:
        goals.append(report_spine)
    for section in blueprint.get("top_level_sections", [])[:4]:
        title = str(section.get("title", "")).strip()
        responsibility = str(section.get("responsibility", "")).strip()
        if title and responsibility:
            goals.append(f"{title}: {responsibility}")
        elif title:
            goals.append(title)
    for node_id, search_goals in list((blueprint.get("node_search_goals") or {}).items())[:4]:
        for search_goal in list(search_goals or [])[:1]:
            goals.append(f"{node_id}: {search_goal}")
    return unique_preserve_order(goals)[:10]




def _build_outline_retrieval_targets(state: "ReportState") -> list[dict[str, Any]]:
    blueprint = state.get("report_blueprint") or {}
    node_titles = blueprint.get("node_titles") or {}
    node_goals = blueprint.get("node_goals") or {}
    node_questions = blueprint.get("node_must_answer_questions") or {}
    node_search_goals = blueprint.get("node_search_goals") or {}
    nodes_by_id = {
        str(node.get("node_id", "")): node
        for node in state.get("outline_nodes", [])
        if str(node.get("node_id", "")).strip()
    }
    attempt_counts = state.get("outline_target_attempt_counts", {}) or {}
    targets: list[dict[str, Any]] = []
    for order, section in enumerate(blueprint.get("top_level_sections", []) or []):
        section_id = str(section.get("node_id", "")).strip() or f"S{order + 1}"
        execution_node_ids = unique_preserve_order(
            [
                str(node_id).strip()
                for node_id in section.get("execution_node_ids", [])
                if str(node_id).strip()
            ]
        )
        child_titles: list[str] = []
        child_goals: list[str] = []
        questions: list[str] = []
        search_goals: list[str] = []
        child_nodes: list[dict[str, Any]] = []
        section_evidence_ids: list[str] = []
        for node_id in execution_node_ids:
            node = nodes_by_id.get(node_id, {})
            child_title = str(node_titles.get(node_id) or node.get("title", "")).strip()
            child_goal = str(node_goals.get(node_id) or node.get("goal", "")).strip()
            if child_title:
                child_titles.append(child_title)
            if child_goal:
                child_goals.append(child_goal)
            questions.extend(
                str(question).strip()
                for question in (
                    node_questions.get(node_id)
                    or node.get("open_questions", [])
                    or []
                )
                if str(question).strip()
            )
            search_goals.extend(
                str(goal).strip()
                for goal in (
                    node_search_goals.get(node_id)
                    or node.get("search_goals", [])
                    or []
                )
                if str(goal).strip()
            )
            node_evidence_ids = unique_preserve_order(
                str(source_id).strip()
                for source_id in node.get("bound_evidence_ids", [])
                if str(source_id).strip()
            )
            section_evidence_ids.extend(node_evidence_ids)
            child_nodes.append(
                {
                    "node_id": node_id,
                    "title": child_title or node_id,
                    "goal": child_goal,
                    "questions": unique_preserve_order(
                        str(question).strip()
                        for question in (
                            node_questions.get(node_id)
                            or node.get("open_questions", [])
                            or []
                        )
                        if str(question).strip()
                    ),
                    "evidence_ids": node_evidence_ids,
                }
            )
        targets.append(
            {
                "section_id": section_id,
                "title": str(section.get("title", "")).strip() or section_id,
                "responsibility": str(section.get("responsibility", "")).strip(),
                "node_ids": execution_node_ids,
                "node_titles": unique_preserve_order(child_titles),
                "node_goals": unique_preserve_order(child_goals),
                "nodes": child_nodes,
                "questions": unique_preserve_order(questions),
                "search_goals": unique_preserve_order(search_goals),
                "attempt_count": max(0, int(attempt_counts.get(section_id, 0) or 0)),
                "evidence_ids": unique_preserve_order(section_evidence_ids),
                "order": order,
            }
        )
    return targets


def _outline_review_priority(target: dict[str, Any], state: "ReportState") -> int:
    review_text = " ".join(
        [
            *[str(item) for item in state.get("outline_refinement_focus", [])],
            *[str(item) for item in state.get("outline_review_gaps", [])],
        ]
    ).lower()
    if not review_text:
        return 0
    section_id = str(target.get("section_id", "")).lower()
    title = str(target.get("title", "")).lower()
    return int(bool((section_id and section_id in review_text) or (title and title in review_text)))


def _select_outline_retrieval_targets(
    state: "ReportState",
) -> list[dict[str, Any]]:
    """Return the complete outline, ordered to surface weakly covered sections first.

    Retriever receives every top-level section and chooses the most valuable gaps
    for the current round.  Ordering is only a hint; it is not a hard scheduler.
    """
    targets = _build_outline_retrieval_targets(state)
    return sorted(
        targets,
        key=lambda target: (
            bool(target.get("evidence_ids")),
            int(target.get("attempt_count", 0)),
            -_outline_review_priority(target, state),
            int(target.get("order", 0)),
        ),
    )


def _display_outline_evidence_id(source_id: str) -> str:
    """Use E-prefixed aliases in outline prompts to avoid S-section ambiguity."""
    normalized = str(source_id or "").strip().upper()
    match = re.fullmatch(r"S(\d+)", normalized)
    return f"E{match.group(1)}" if match else normalized


def _format_outline_retrieval_targets(targets: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for target in targets:
        evidence_aliases = [
            _display_outline_evidence_id(source_id)
            for source_id in target.get("evidence_ids", [])
            if str(source_id).strip()
        ]
        evidence_label = ", ".join(evidence_aliases) or "None"
        lines.append(
            f"- {target['section_id']} {target['title']}（Evidence: {evidence_label}）\n"
            f"  职责：{target.get('responsibility') or 'none'}\n"
            f"  历史检索轮次：{target.get('attempt_count', 0)}"
        )
        for node in target.get("nodes", []):
            node_aliases = [
                _display_outline_evidence_id(source_id)
                for source_id in node.get("evidence_ids", [])
                if str(source_id).strip()
            ]
            lines.append(
                f"  - {node.get('node_id', 'N?')} {node.get('title', '未命名')}："
                f"{node.get('goal') or 'none'}（Evidence: {', '.join(node_aliases) or 'None'}）"
            )
            for question in node.get("questions", []):
                lines.append(f"    - Question: {question}")
    return "\n".join(lines) or "- none"


def _outline_global_queries(
    *,
    state: "ReportState",
    query_intents: list[str],
    outline_goals: list[str],
    outline_targets: list[dict[str, Any]] | None = None,
) -> list[str]:
    # These are final model-authored search strings. Code preserves order and text exactly.
    del state, outline_goals, outline_targets
    return list(query_intents)




def _clean_signal_lines(text: str) -> list[str]:
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("##"):
            continue
        line = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
        if ":" in line:
            _, remainder = line.split(":", 1)
            line = remainder.strip() or line
        line = re.sub(r"\s+", " ", line).strip(" .")
        if line:
            cleaned_lines.append(line[:100])
    return unique_preserve_order(cleaned_lines)


def _targeted_queries(
    *,
    state: "ReportState",
    current_node: dict,
    query_intents: list[str],
    section_contract: dict,
    evidence_cards: list[dict],
    section_brief: str,
    review_note: str,
    postwrite_note: str,
    previous_draft: str,
) -> list[str]:
    del (
        state,
        current_node,
        section_contract,
        evidence_cards,
        section_brief,
        review_note,
        postwrite_note,
        previous_draft,
    )
    return unique_preserve_order(query_intents)



def _fallback_query_intents(current_node: dict) -> list[str]:
    return [
        current_node["goal"],
        "evidence summary",
        "conflicting findings",
        "structured dataset",
    ]


def _fallback_queries(state: "ReportState", current_node: dict) -> list[str]:
    return _contextualize_queries(
        state=state,
        current_node=current_node,
        query_intents=_fallback_query_intents(current_node),
    )


def _parse_outline_query_batch(output: str) -> tuple[list[str], list[dict[str, Any]]]:
    payload = _extract_json_payload(str(output))
    raw_queries = payload.get("queries", []) if isinstance(payload, dict) else payload
    if not isinstance(raw_queries, list):
        raise ValueError("queries must be a list.")
    queries: list[str] = []
    records: list[dict[str, Any]] = []
    for item in raw_queries:
        if not isinstance(item, dict):
            raise ValueError("Each query must be an object containing target_ids, problem, and query.")
        query = item.get("query")
        problem = item.get("problem")
        target_ids = item.get("target_ids")
        if not isinstance(query, str):
            raise ValueError("Each query object must contain a string query.")
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError("Each query object must contain a non-empty string problem.")
        if not isinstance(target_ids, list) or not target_ids:
            raise ValueError("Each query object must contain a non-empty target_ids list.")
        if not all(isinstance(target_id, str) and target_id.strip() for target_id in target_ids):
            raise ValueError("Each target_ids item must be a non-empty string.")
        if not query.strip():
            raise ValueError("Queries must be non-empty strings.")
        queries.append(query)
        records.append({
            "target_ids": list(target_ids),
            "problem": str(problem),
            "query": query,
        })
    return queries, records


def _build_outline_query_repair_prompt(
    raw_output: str,
    parse_error: Exception,
    language: str = "zh",
) -> str:
    if language == "en":
        return (
            "The previous Retriever query-batch output could not be parsed. Repair only the JSON format; "
            "do not re-plan retrieval or add, delete, rewrite, merge, deduplicate, reorder, or truncate any "
            "target_ids, problem, or query. If the original output lacks the actual semantic content of "
            "target_ids, problem, or query, do not guess or invent it.\n"
            'Return exactly: {"queries":[{"target_ids":["S1"],"problem":"...","query":"..."}]}.\n'
            f"Parse error: {truncate(str(parse_error), 500)}\n"
            "Original output requiring format-only repair:\n"
            "---BEGIN RAW OUTPUT---\n"
            f"{raw_output}\n"
            "---END RAW OUTPUT---"
        )
    return (
        "上一次 Retriever 查询批次输出无法按要求解析。请只修复 JSON 格式，不要重新规划检索，"
        "不要增删、改写、合并、去重、重排或截断任何 target_ids、problem 和 query。"
        "如果原输出缺失 target_ids、problem 或 query 的实际语义内容，不得猜测或补造。\n"
        "必须严格返回：{\"queries\":[{\"target_ids\":[\"S1\"],\"problem\":\"...\",\"query\":\"...\"}]}。\n"
        f"解析错误：{truncate(str(parse_error), 500)}\n"
        "以下是需要进行纯格式修复的原始输出：\n"
        "---BEGIN RAW OUTPUT---\n"
        f"{raw_output}\n"
        "---END RAW OUTPUT---"
    )


def _request_outline_query_batch(
    *,
    runtime: "GraphRuntime",
    system_prompt: str,
    user_prompt: str,
    language: str = "zh",
) -> tuple[list[str], list[dict[str, str]], dict[str, Any]]:
    diagnostics: dict[str, Any] = {
        "generation_attempt_count": 0,
        "regeneration_count": 0,
        "repair_attempt_count": 0,
        "repair_succeeded": False,
        "schema_failure_seen": False,
        "recovered": False,
        "attempt_errors": [],
    }
    last_error: Exception | None = None

    for generation_index in range(_OUTLINE_QUERY_REGENERATION_RETRIES + 1):
        if generation_index:
            diagnostics["regeneration_count"] = generation_index
            _verbose_print(
                runtime,
                f"[RETRIEVER-BATCH] regenerating invalid query batch "
                f"attempt={generation_index}/{_OUTLINE_QUERY_REGENERATION_RETRIES}",
            )
            regeneration_instruction = (
                "The previous query batch and its format-only repair still could not be parsed. "
                "Generate a complete query batch again while continuing to follow the retrieval scope "
                "and JSON-output requirements above exactly."
                if language == "en"
                else "上一份查询批次及其纯格式修复结果仍无法解析。请重新生成一份完整查询批次，继续严格遵守以上检索范围和 JSON 输出要求。"
            )
            generation_prompt = f"{user_prompt}\n\n{regeneration_instruction}"
        else:
            generation_prompt = user_prompt

        diagnostics["generation_attempt_count"] += 1
        raw_output = runtime.llm_service.complete_json("retriever", system_prompt, generation_prompt)
        try:
            queries, records = _parse_outline_query_batch(raw_output)
            diagnostics["recovered"] = bool(generation_index)
            return queries, records, diagnostics
        except Exception as parse_error:
            last_error = parse_error
            diagnostics["schema_failure_seen"] = True
            diagnostics["attempt_errors"].append(
                f"generation_{generation_index + 1}: {truncate(str(parse_error), 500)}"
            )
            _verbose_print(
                runtime,
                f"[RETRIEVER-BATCH] query JSON parse failed; attempting format repair "
                f"generation={generation_index + 1}",
            )

        diagnostics["repair_attempt_count"] += 1
        repair_prompt = _build_outline_query_repair_prompt(raw_output, last_error, language)
        try:
            repaired_output = runtime.llm_service.complete_json("retriever", system_prompt, repair_prompt)
            queries, records = _parse_outline_query_batch(repaired_output)
            diagnostics["repair_succeeded"] = True
            diagnostics["recovered"] = True
            return queries, records, diagnostics
        except Exception as repair_error:
            last_error = repair_error
            diagnostics["attempt_errors"].append(
                f"repair_{generation_index + 1}: {truncate(str(repair_error), 500)}"
            )
            _verbose_print(
                runtime,
                f"[RETRIEVER-BATCH] format repair failed "
                f"generation={generation_index + 1}; "
                f"regenerations_remaining={_OUTLINE_QUERY_REGENERATION_RETRIES - generation_index}",
            )

    raise ValueError(
        "Retriever outline query batch remained invalid after the initial generation, "
        f"{_OUTLINE_QUERY_REGENERATION_RETRIES} regeneration attempts, and one format repair per generation. "
        f"Last error: {last_error}"
    )


def _format_outline_query_history(state: "ReportState") -> str:
    return format_outline_query_history(state, language=state_output_language(state))


def _run_outline_tavily_batch(
    *, runtime: "GraphRuntime", queries: list[str], remaining_budget: int, result_limit: int
) -> tuple[list[tuple[str, str, dict[str, Any]]], dict[str, int], list[str], list[str], list[str], bool]:
    if remaining_budget < len(queries):
        return [], {"tavily_call_count": 0, "jina_call_count": 0, "pubmed_call_count": 0}, [], [], [
            f"outline_query_batch_resource_blocked: required={len(queries)} remaining={remaining_budget}"
        ], True
    tool_name = _resolve_registered_tool_name(runtime, "tavily_search", "web_search", "jina_search")
    if not tool_name:
        return [], {"tavily_call_count": 0, "jina_call_count": 0, "pubmed_call_count": 0}, [], [], [
            "outline_query_batch_resource_blocked: no Tavily-compatible tool registered"
        ], True
    hits: list[tuple[str, str, dict[str, Any]]] = []
    usage = {"tavily_call_count": 0, "jina_call_count": 0, "pubmed_call_count": 0}
    executed: list[str] = []
    calls: list[str] = []
    errors: list[str] = []
    for query in queries:
        executed.append(query)
        calls.append(f"{tool_name}(query={truncate(query, 80)},limit={result_limit})")
        try:
            usage["tavily_call_count"] += 1
            usage["jina_call_count"] += 1
            raw_output = runtime.tool_registry.call_tool(tool_name, {"query": query, "limit": result_limit})
        except Exception as exc:
            errors.append(f"{tool_name}: {truncate(str(exc), 200)}")
            continue
        for result in _normalize_tool_results(raw_output):
            hits.append((tool_name, query, dict(result)))
    return hits, usage, executed, calls, errors, False


def _parse_query_lines(output: str) -> list[str]:
    text = str(output).strip()
    try:
        payload = _extract_json_payload(text)
        if text.startswith("{") and not isinstance(payload, dict):
            return []
        raw_queries = payload.get("queries", []) if isinstance(payload, dict) else payload
        if isinstance(raw_queries, list):
            parsed = unique_preserve_order(
                [str(item).strip() for item in raw_queries if str(item).strip()]
            )
            if parsed:
                return parsed
    except Exception:
        if text.startswith(("{", "[")):
            return []
        # Keep accepting plain lines from cheap offline/test models.
    queries: list[str] = []
    for line in text.splitlines():
        cleaned = line.strip().lstrip("-*0123456789. ").strip()
        if cleaned:
            queries.append(cleaned)
    return unique_preserve_order(queries)


def _annotate_result(
    result: dict,
    *,
    current_node: dict,
    query: str,
    retrieval_mode: str,
    target_ids: list[str] | None = None,
    problem: str = "",
) -> dict:
    enriched = dict(result)
    raw_metadata = dict(enriched.get("raw_metadata", {}))
    metadata_update: dict[str, Any] = {
        "retrieval_node_id": current_node["node_id"],
        "retrieval_node_title": current_node["title"],
        "retrieval_query": query,
        "retrieval_problem": str(problem),
        "retrieval_mode": retrieval_mode,
    }
    if target_ids:
        metadata_update["retrieval_target_ids"] = list(target_ids)
    raw_metadata.update(metadata_update)
    enriched["raw_metadata"] = raw_metadata
    return enriched


def _annotate_outline_result(
    result: dict,
    *,
    query: str,
    retrieval_mode: str,
    target_ids: list[str] | None = None,
    problem: str = "",
) -> dict:
    enriched = dict(result)
    raw_metadata = dict(enriched.get("raw_metadata", {}))
    metadata_update: dict[str, Any] = {
        "retrieval_node_id": "GLOBAL",
        "retrieval_node_title": "Outline Refinement",
        "retrieval_query": query,
        "retrieval_problem": str(problem).strip(),
        "retrieval_mode": retrieval_mode,
    }
    if target_ids:
        metadata_update["outline_target_section_ids"] = list(target_ids)
    raw_metadata.update(metadata_update)
    enriched["raw_metadata"] = raw_metadata
    return enriched


def _goal_for_query(query: str, search_goals: list[str]) -> str | None:
    if not search_goals:
        return None
    query_terms = tokenize(query)
    best_goal = search_goals[0]
    best_score = -1
    for goal in search_goals:
        score = len(query_terms.intersection(tokenize(goal)))
        if score > best_score:
            best_goal = goal
            best_score = score
    return best_goal


def _update_evidence_master_ledger(
    state: "ReportState",
    *,
    node_id: str,
    search_goals: list[str],
    node_evidence_ids: list[str],
    registered_entries: list,
) -> dict[str, object]:
    existing_ledger = state.get("evidence_master_ledger") or {}
    master_source_ids = unique_preserve_order(
        list(existing_ledger.get("master_source_ids", [])) + [entry.source_id for entry in registered_entries]
    )
    master_source_id_set = set(master_source_ids)
    node_allowed_evidence_ids = {
        existing_node_id: list(source_ids)
        for existing_node_id, source_ids in (existing_ledger.get("node_allowed_evidence_ids") or {}).items()
    }
    node_allowed_evidence_ids[node_id] = list(node_evidence_ids)

    node_search_goal_evidence_map = {
        existing_node_id: {
            goal: list(source_ids)
            for goal, source_ids in goal_map.items()
        }
        for existing_node_id, goal_map in (existing_ledger.get("node_search_goal_evidence_map") or {}).items()
    }
    goal_map = {
        goal: list(node_search_goal_evidence_map.get(node_id, {}).get(goal, []))
        for goal in search_goals
    }
    for entry in registered_entries:
        retrieval_queries = unique_preserve_order(
            [
                str(hit.get("query", "")).strip()
                for hit in entry.raw_metadata.get("retrieval_hits", [])
                if isinstance(hit, dict) and str(hit.get("query", "")).strip()
            ]
            + [str(entry.raw_metadata.get("retrieval_query", "")).strip()]
        )
        for retrieval_query in retrieval_queries:
            matched_goal = _goal_for_query(retrieval_query, search_goals)
            if not matched_goal:
                continue
            goal_map[matched_goal] = unique_preserve_order(
                goal_map.get(matched_goal, []) + [entry.source_id]
            )
    node_search_goal_evidence_map[node_id] = goal_map

    node_used_evidence_ids: dict[str, list[str]] = {}
    for existing_node_id, source_ids in (existing_ledger.get("node_used_evidence_ids") or {}).items():
        filtered_ids = [
            source_id
            for source_id in unique_preserve_order([str(item).strip() for item in source_ids if str(item).strip()])
            if source_id in master_source_id_set
        ]
        if filtered_ids:
            node_used_evidence_ids[str(existing_node_id)] = filtered_ids

    global_used_source_ids = [
        source_id
        for source_id in unique_preserve_order(
            [str(item).strip() for item in existing_ledger.get("global_used_source_ids", []) if str(item).strip()]
        )
        if source_id in master_source_id_set
    ]

    node_citation_trace: dict[str, list[str]] = {}
    for existing_node_id, source_ids in (existing_ledger.get("node_citation_trace") or {}).items():
        filtered_ids = [
            source_id
            for source_id in unique_preserve_order([str(item).strip() for item in source_ids if str(item).strip()])
            if source_id in master_source_id_set
        ]
        if filtered_ids:
            node_citation_trace[str(existing_node_id)] = filtered_ids

    return {
        "registry_key": str(existing_ledger.get("registry_key", "evidence_registry")).strip() or "evidence_registry",
        "registry_semantics": str(existing_ledger.get("registry_semantics", "global_master_registry")).strip()
        or "global_master_registry",
        "master_source_ids": master_source_ids,
        "node_allowed_evidence_ids": node_allowed_evidence_ids,
        "node_search_goal_evidence_map": node_search_goal_evidence_map,
        "node_used_evidence_ids": node_used_evidence_ids,
        "global_used_source_ids": global_used_source_ids,
        "node_citation_trace": node_citation_trace,
    }


_TOOL_MODE_SYSTEM_PROMPT = (
    "You are a search-query sub-agent operating in tool-calling mode.\n"
    "In node-level modes, use the evidence bound to the current node to identify remaining gaps.\n"
    "In outline_global mode, use the complete outline, its evidence-coverage annotations, and review gaps to choose high-value search targets.\n"
    "Generate focused search queries only for remaining gaps and use the available search tools.\n"
    "Do not modify the outline, select URLs for admission, or admit evidence; separate agents handle those steps.\n"
    "When finished, return only: {\"done\":true}."
)
_TOOL_MODE_MAX_ROUNDS = 4
_URL_SELECTOR_SYSTEM_PROMPT = (
    "You are an independent URL-selection sub-agent. "
    "Select relevant URLs from search-result metadata and return only the requested minimal JSON."
)

_TOOL_MODE_MAX_LIMIT = 5
_TOOL_MODE_MAX_PUBMED_CALLS_PER_STEP = 999
_TOOL_MODE_TOOL_NAMES = ("tavily_search", "pubmed_search")


class ToolModeExecutionError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        usage_delta: dict[str, int],
        tool_calls: list[str],
        tool_errors: list[str],
        executed_queries: list[str] | None = None,
        outline_target_query_counts: dict[str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.usage_delta = dict(usage_delta)
        self.tool_calls = list(tool_calls)
        self.tool_errors = list(tool_errors)
        self.executed_queries = list(executed_queries or [])
        self.outline_target_query_counts = dict(outline_target_query_counts or {})


_FALLBACK_MAX_PUBMED_CALLS_PER_STEP = 999
_HYDRATED_TEXT_PREVIEW_LIMIT = 1400
_RETRIEVAL_USAGE_KEYS = (
    "tavily_call_count",
    "jina_call_count",
    "pubmed_call_count",
    "outline_tavily_call_count",
    "prewrite_tavily_call_count",
    "postwrite_tavily_call_count",
    "outline_global_retrieval_count",
    "baseline_retrieval_count",
    "targeted_retrieval_count",
)


def _coerce_tool_limit(value: Any, *, default: int = _TOOL_MODE_MAX_LIMIT) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(1, min(parsed, _TOOL_MODE_MAX_LIMIT))


def _is_medical_context(state: "ReportState", current_node: dict | None) -> bool:
    medical_terms = (
        "disease",
        "clinical",
        "patient",
        "therapy",
        "drug",
        "medical",
        "parkinson",
        "\u5e15\u91d1\u68ee",
        "\u75be\u75c5",
        "\u4e34\u5e8a",
        "\u60a3\u8005",
        "\u75c7\u72b6",
        "\u6cbb\u7597",
        "\u5206\u671f",
        "\u533b\u5b66",
    )
    context_parts = [str(state.get("normalized_query", "")).strip()]
    if current_node is not None:
        context_parts.extend(
            [
                str(current_node.get("title", "")).strip(),
                str(current_node.get("goal", "")).strip(),
                " ".join(str(item).strip() for item in current_node.get("open_questions", []) if str(item).strip()),
            ]
        )
    merged = " ".join(part for part in context_parts if part).lower()
    return should_use_medical_tools(merged) or any(term in merged for term in medical_terms)


def _sanitize_retrieval_usage_summary(raw_summary: dict[str, Any] | None) -> dict[str, int]:
    summary: dict[str, int] = {key: 0 for key in _RETRIEVAL_USAGE_KEYS}
    for key in _RETRIEVAL_USAGE_KEYS:
        try:
            summary[key] = max(0, int((raw_summary or {}).get(key, 0)))
        except (TypeError, ValueError):
            summary[key] = 0
    return summary


def _retrieval_mode_counter_key(retrieval_mode: str) -> str:
    if retrieval_mode == "outline_global":
        return "outline_global_retrieval_count"
    if retrieval_mode == "targeted":
        return "targeted_retrieval_count"
    return "baseline_retrieval_count"


def _merge_retrieval_usage_summary(
    state: "ReportState",
    *,
    retrieval_mode: str,
    jina_delta: int,
    pubmed_delta: int,
) -> tuple[dict[str, int], dict[str, int]]:
    summary = _sanitize_retrieval_usage_summary(state.get("retrieval_usage_summary"))
    delta = {key: 0 for key in _RETRIEVAL_USAGE_KEYS}
    delta["tavily_call_count"] = max(0, int(jina_delta))
    delta["jina_call_count"] = max(0, int(jina_delta))
    delta["pubmed_call_count"] = max(0, int(pubmed_delta))
    phase_key = {
        "outline_global": "outline_tavily_call_count",
        "targeted": "postwrite_tavily_call_count",
    }.get(retrieval_mode, "prewrite_tavily_call_count")
    delta[phase_key] = max(0, int(jina_delta))
    delta[_retrieval_mode_counter_key(retrieval_mode)] = 1
    for key, value in delta.items():
        summary[key] = max(0, int(summary.get(key, 0)) + int(value))
    return summary, delta



def _jina_step_budget(
    *,
    runtime: "GraphRuntime",
    state: "ReportState",
    retrieval_mode: str,
    node_id: str | None = None,
    default_step_budget: int | None = None,
) -> int:
    """Return the remaining Tavily calls in the independent phase budget pool."""
    del node_id, default_step_budget
    summary = _sanitize_retrieval_usage_summary(state.get("retrieval_usage_summary"))
    if retrieval_mode == "outline_global":
        cap = max(0, int(runtime.config.max_tavily_calls_outline))
        used = summary.get("outline_tavily_call_count", 0)
    elif retrieval_mode == "targeted":
        cap = max(0, int(runtime.config.max_tavily_calls_postwrite))
        used = summary.get("postwrite_tavily_call_count", 0)
    else:
        cap = max(0, int(runtime.config.max_tavily_calls_prewrite))
        used = summary.get("prewrite_tavily_call_count", 0)
    return max(0, cap - max(0, int(used)))



def _extract_explicit_year_range(text: str) -> tuple[int, int] | None:
    normalized = " ".join(str(text).split())
    patterns = (
        r"\b((?:19|20)\d{2})\s*(?:-|\u2013|\u2014|to|through|until)\s*((?:19|20)\d{2})\b",
        r"\bfrom\s+((?:19|20)\d{2})\s+(?:to|through|until)\s+((?:19|20)\d{2})\b",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if not match:
            continue
        start_year, end_year = int(match.group(1)), int(match.group(2))
        return min(start_year, end_year), max(start_year, end_year)
    return None


def _apply_pubmed_year_scope(query: str, year_range: tuple[int, int] | None) -> str:
    normalized = " ".join(str(query).split())
    if not normalized or not year_range or "[date - publication]" in normalized.lower():
        return normalized
    start_year, end_year = year_range
    date_filter = f'("{start_year}"[Date - Publication] : "{end_year}"[Date - Publication])'
    if re.search(r"\b(?:AND|OR|NOT)\b|[\"()[\]]", normalized, flags=re.IGNORECASE):
        return f"{normalized} AND {date_filter}"

    stopwords = {
        "a", "an", "and", "are", "as", "at", "by", "evidence", "for", "from", "in",
        "into", "of", "on", "or", "published", "public", "recent", "the", "through", "to",
        "using", "with",
    }
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9'-]*|(?:19|20)\d{2}", normalized)
    content_terms: list[str] = []
    seen_terms: set[str] = set()
    for token in tokens:
        lowered = token.lower().strip("'-")
        if not lowered or lowered in stopwords or token.isdigit() or lowered in seen_terms:
            continue
        seen_terms.add(lowered)
        content_terms.append(token)
    compact = " ".join(content_terms[:6]).strip() or normalized
    return f"{compact} AND {date_filter}"


def _resolve_registered_tool_name(runtime: "GraphRuntime", *candidates: str) -> str:
    for name in candidates:
        if not name:
            continue
        try:
            runtime.tool_registry.get(name)
            return name
        except KeyError:
            continue
    return ""




def _normalize_tool_results(raw_output: Any) -> list[dict[str, Any]]:
    if isinstance(raw_output, dict):
        outputs = [raw_output]
    elif isinstance(raw_output, list):
        outputs = raw_output
    else:
        return []

    normalized: list[dict[str, Any]] = []
    for item in outputs:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url", "")).strip()
        if not url:
            continue
        metadata = item.get("raw_metadata", {})
        normalized.append(
            {
                "title": str(item.get("title", "Untitled source")).strip() or "Untitled source",
                "url": url,
                "source_type": str(item.get("source_type", "web")).strip() or "web",
                "snippet": str(item.get("snippet", "")).strip(),
                "locator": item.get("locator"),
                "confidence": float(item.get("confidence", 0.5)),
                "raw_metadata": dict(metadata) if isinstance(metadata, dict) else {},
            }
        )
    return normalized


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = str(raw_text).strip()
    if text.startswith("```"):
        fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
        text = fenced or text
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output.")
    return json.loads(text[start : end + 1])


_ADMISSION_ACTIONS = {"admit", "hydrate", "reject"}


def _sanitize_admission_action(value: Any) -> str:
    action = str(value or "").strip().lower()
    return action if action in _ADMISSION_ACTIONS else ""


def _extract_json_payload(raw_text: str) -> dict[str, Any] | list[Any]:
    text = str(raw_text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip() or text
    try:
        parsed = json.loads(text)
        if isinstance(parsed, (dict, list)):
            return parsed
    except Exception:
        pass

    try:
        return _extract_json_object(text)
    except Exception:
        start = text.find("[")
        end = text.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON payload found in model output.")
        parsed_list = json.loads(text[start : end + 1])
        if not isinstance(parsed_list, list):
            raise ValueError("JSON payload is not a list.")
        return parsed_list


def _candidate_content_type(candidate: dict[str, Any]) -> str:
    url = str(candidate.get("url", "")).strip()
    source_type = str(candidate.get("source_type", "")).strip().lower()
    path = urlparse(url).path.lower() if url else ""
    return "pdf" if source_type == "pdf" or path.endswith(".pdf") else "html"


def _retrieval_intents_from_metadata(raw_metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Return model-authored retrieval intents without inferring or rewriting semantics."""
    intents: list[dict[str, Any]] = []
    raw_hits = [item for item in raw_metadata.get("retrieval_hits", []) if isinstance(item, dict)]
    if raw_hits:
        for hit in raw_hits:
            query = str(hit.get("query", "")).strip()
            problem = str(hit.get("problem", "")).strip()
            target_ids = [
                str(item).strip()
                for item in hit.get("target_ids", []) or []
                if str(item).strip()
            ]
            if not query and not problem and not target_ids:
                continue
            intents.append({"target_ids": target_ids, "problem": problem, "query": query})
    else:
        query = str(
            raw_metadata.get("retrieval_query")
            or raw_metadata.get("effective_query")
            or raw_metadata.get("query", "")
        ).strip()
        problem = str(raw_metadata.get("retrieval_problem", "")).strip()
        target_ids = [
            str(item).strip()
            for item in (
                raw_metadata.get("retrieval_target_ids")
                or raw_metadata.get("outline_target_section_ids", [])
                or []
            )
            if str(item).strip()
        ]
        if query or problem or target_ids:
            intents.append({"target_ids": target_ids, "problem": problem, "query": query})

    unique: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, ...], str, str]] = set()
    for intent in intents:
        key = (
            tuple(intent.get("target_ids", []) or []),
            str(intent.get("problem", "")),
            str(intent.get("query", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(intent)
    return unique


def _build_candidate_records(candidates: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for candidate_id, item in candidates.items():
        raw_metadata = dict(item.get("raw_metadata", {}) or {})
        url = str(item.get("url", ""))
        source_query = str(
            raw_metadata.get("retrieval_query")
            or raw_metadata.get("effective_query")
            or raw_metadata.get("query", "")
        )
        records.append(
            {
                "candidate_id": candidate_id,
                "title": item.get("title", ""),
                "url": url,
                "snippet": truncate(str(item.get("snippet", "")), 500),
                "source_domain": urlparse(url).netloc.lower(),
                "source_query": source_query,
                "retrieval_intents": _retrieval_intents_from_metadata(raw_metadata),
                "content_type": _candidate_content_type(item),
            }
        )
    return records


def _read_intent_key_from_parts(
    *,
    url: str,
    target_ids: list[str] | tuple[str, ...] | None,
    problem: str,
    query: str,
) -> str:
    """Build a mechanical read-intent key without changing model-authored semantics."""
    normalized_url = normalize_url(url)
    if not normalized_url:
        return ""
    payload = {
        "url": normalized_url,
        "target_ids": [str(item).strip() for item in (target_ids or []) if str(item).strip()],
        "problem": str(problem).strip(),
        "query": str(query).strip(),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _candidate_read_intent_key(candidate: dict[str, Any]) -> str:
    raw_metadata = dict(candidate.get("raw_metadata", {}) or {})
    intents = _retrieval_intents_from_metadata(raw_metadata)
    if intents:
        intent = intents[0]
        return _read_intent_key_from_parts(
            url=str(candidate.get("url", "")),
            target_ids=list(intent.get("target_ids", []) or []),
            problem=str(intent.get("problem", "")),
            query=str(intent.get("query", "")),
        )
    return _read_intent_key_from_parts(
        url=str(candidate.get("url", "")),
        target_ids=list(raw_metadata.get("outline_target_section_ids", []) or []),
        problem=str(raw_metadata.get("retrieval_problem", "")),
        query=str(
            raw_metadata.get("retrieval_query")
            or raw_metadata.get("effective_query")
            or raw_metadata.get("query", "")
        ),
    )


def _candidate_selector_group_key(candidate: dict[str, Any], *, fallback: str) -> str:
    """Group SelectURL work by the exact model-authored retrieval intent."""
    key = _candidate_read_intent_key(candidate)
    if not key:
        return f"candidate:{fallback}"
    try:
        payload = json.loads(key)
    except Exception:
        return key
    payload.pop("url", None)
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _reindex_candidates(candidates: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    reindexed: dict[str, dict[str, Any]] = {}
    for index, candidate in enumerate(candidates.values(), start=1):
        candidate_id = f"F{index}"
        copied = copy.deepcopy(candidate)
        metadata = dict(copied.get("raw_metadata", {}) or {})
        metadata["candidate_id"] = candidate_id
        copied["raw_metadata"] = metadata
        reindexed[candidate_id] = copied
    return reindexed

def _deduplicate_candidates_by_read_intent(
    candidates: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], int]:
    """Collapse only exact repeated read intents; same URL under another query is preserved."""
    deduplicated: dict[str, dict[str, Any]] = {}
    candidate_id_by_intent: dict[str, str] = {}
    duplicate_count = 0
    for candidate_id, raw_candidate in candidates.items():
        candidate = dict(raw_candidate)
        intent_key = _candidate_read_intent_key(candidate)
        metadata = dict(candidate.get("raw_metadata", {}) or {})
        hit = {
            "candidate_id": candidate_id,
            "query": str(
                metadata.get("effective_query")
                or metadata.get("retrieval_query")
                or metadata.get("query", "")
            ).strip(),
            "problem": str(metadata.get("retrieval_problem", "")).strip(),
            "target_ids": [
                str(item).strip()
                for item in (
                    metadata.get("retrieval_target_ids")
                    or metadata.get("outline_target_section_ids", [])
                    or []
                )
                if str(item).strip()
            ],
            "retrieval_mode": str(metadata.get("retrieval_mode", "")).strip(),
        }
        hits = [dict(item) for item in metadata.get("retrieval_hits", []) if isinstance(item, dict)]
        if hit not in hits:
            hits.append(hit)
        metadata["retrieval_hits"] = hits
        metadata["retrieval_hit_count"] = len(hits)
        candidate["raw_metadata"] = metadata

        if not intent_key or intent_key not in candidate_id_by_intent:
            deduplicated[candidate_id] = candidate
            if intent_key:
                candidate_id_by_intent[intent_key] = candidate_id
            continue

        duplicate_count += 1
        existing_id = candidate_id_by_intent[intent_key]
        existing = deduplicated[existing_id]
        existing_metadata = dict(existing.get("raw_metadata", {}) or {})
        existing_hits = [
            dict(item)
            for item in existing_metadata.get("retrieval_hits", [])
            if isinstance(item, dict)
        ]
        for item in hits:
            if item not in existing_hits:
                existing_hits.append(item)
        existing_metadata.update(
            {
                key: value
                for key, value in metadata.items()
                if key not in {"retrieval_hits", "retrieval_hit_count"}
            }
        )
        existing_metadata["retrieval_hits"] = existing_hits
        existing_metadata["retrieval_hit_count"] = len(existing_hits)
        existing_metadata["outline_target_section_ids"] = unique_preserve_order(
            str(target_id).strip()
            for item in existing_hits
            for target_id in (item.get("target_ids", []) or [])
            if str(target_id).strip()
        )
        existing["raw_metadata"] = existing_metadata
        if len(str(candidate.get("snippet", ""))) > len(str(existing.get("snippet", ""))):
            existing["snippet"] = candidate.get("snippet", "")
        existing["confidence"] = max(
            float(existing.get("confidence", 0.0) or 0.0),
            float(candidate.get("confidence", 0.0) or 0.0),
        )
    return deduplicated, duplicate_count



def _build_conservative_fallback_reviews(
    *,
    candidates: dict[str, dict[str, Any]],
    node_label: str,
    retrieval_mode: str,
    path: str,
) -> list[dict[str, str]]:
    reviews: list[dict[str, str]] = []
    for candidate_id in candidates:
        action = "reject"
        reason = "URL screening output invalid; conservative reject."
        reviews.append(
            {
                "candidate_id": candidate_id,
                "action": action,
                "reason": reason,
                "node_id": node_label,
                "retrieval_mode": retrieval_mode,
                "path": path,
            }
        )
    return reviews


def _admission_scope_context(state: "ReportState", current_node: dict | None) -> list[str]:
    if current_node is not None:
        return unique_preserve_order(
            [
                str(current_node.get("title", "")).strip(),
                str(current_node.get("goal", "")).strip(),
            ]
        )
    blueprint = state.get("report_blueprint", {}) or {}
    context = [
        str(blueprint.get("global_thesis", "")).strip(),
        str(blueprint.get("report_spine", "")).strip(),
    ]
    context.extend(
        str(section.get("responsibility", "")).strip()
        for section in (blueprint.get("top_level_sections", []) or [])
        if str(section.get("responsibility", "")).strip()
    )
    return unique_preserve_order(context)[:10]


def _build_admission_final_prompt(
    *,
    candidate_records: list[dict[str, Any]],
    node_label: str,
    retrieval_mode: str,
    must_answer_questions: list[str],
    scope_context: list[str],
    language: str = "zh",
) -> str:
    del node_label
    if language == "en":
        outline_rules = ""
        if retrieval_mode == "outline_global":
            outline_rules = (
                "- This candidate pool belongs to one Retriever intent; compare only sources for that intent.\n"
                "- Prefer official institutions, rating agencies, regulators, methodologies, annual reports, and other primary sources.\n"
                "- PDFs cannot currently be read; when content_type is available, prefer processable HTML pages.\n"
                "- There is no fixed quantity limit; every valid selected candidate will be attempted.\n"
            )
        return (
            "You are an independent SelectURL sub-agent. Using candidate IDs, titles, URLs, source domains, "
            "the Retriever's verbatim retrieval_intents (target_ids, problem, query), and search snippets, "
            "select pages worth reading from this single-intent candidate pool.\n"
            "Return valid JSON only, without Markdown, reasons, or extra fields:\n"
            '{"selected_ids":["F1","F3"],"advanced_ids":["F3"]}\n'
            "Rules:\n"
            "- selected_ids may only copy candidate_id values from the pool; never return or rewrite full URLs.\n"
            "- advanced_ids must be copied from selected_ids; do not put ordinary continuous-prose pages there.\n"
            "- Also put a candidate in advanced_ids when its key answer is likely in a table, ranking, statistical table, complex structured page, or embedded content; those pages later use Tavily advanced extraction.\n"
            "- News, ordinary notices, blogs, and normal company pages usually use basic extraction, so put them only in selected_ids. Official status alone does not justify advanced extraction.\n"
            "- Preserve value order and include each ID at most once.\n"
            "- Select every genuinely worthwhile candidate, with no fixed count; selected_ids may be empty.\n"
            "- Select only sources directly relevant to the retrieval objective whose body may answer it or provide primary Evidence. Interpret the real Evidence need primarily from retrieval_intents.problem; query is only the executed search string. A page need not cover every entity, metric, or qualifier appearing in query.\n"
            "- Exclude duplicates, aggregators, login pages, irrelevant pages, and incidental mentions.\n"
            "- Search snippets are not final Evidence; selected HTML pages will be read in full.\n"
            f"{outline_rules}"
            "- Return empty arrays when no source is usable.\n\n"
            f"Retrieval mode: {retrieval_mode}\n"
            f"Search objectives: {must_answer_questions or scope_context or ['none']}\n\n"
            f"Candidate pool:\n{json.dumps(candidate_records, ensure_ascii=False)}"
        )
    outline_rules = ""
    if retrieval_mode == "outline_global":
        outline_rules = (
            "- 本次候选池只对应一个 Retriever 检索意图；只比较这个检索意图自己的候选来源。\n"
            "- 优先官方机构、评级机构、监管机构、方法论、年报和其他一手来源。\n"
            "- PDF 当前无法读取；候选带有 content_type 提示时，优先选择能够处理的 HTML 页面。\n"
            "- 不设固定数量上限；选择多少个合法候选编号，系统就尝试处理多少个。\n"
        )
    return (
        "你是独立的 SelectURL 子 agent。根据候选编号、标题、URL、来源域名、Retriever 原样生成的 retrieval_intents（target_ids、problem、query）和搜索摘要，从当前单个检索意图的候选池中筛选值得读取正文的网页。\n"
        "只返回合法 JSON，不要 Markdown、理由或额外字段：\n"
        '{"selected_ids":["F1","F3"],"advanced_ids":["F3"]}\n'
        "规则：\n"
        "- selected_ids 只能复制候选池中的 candidate_id，不得返回或重写完整 URL。\n"
        "- advanced_ids 只能从 selected_ids 中复制 candidate_id；普通连续正文网页不要放入 advanced_ids。\n"
        "- 如果网页的关键答案很可能位于表格、排行榜、统计数据表、复杂结构化页面或嵌入式内容中，把该 candidate_id 同时放入 advanced_ids；这些网页后续使用 Tavily advanced extraction。\n"
        "- 新闻、普通公告、博客、普通公司网页等以连续正文为主的页面通常使用 basic extraction，因此只放入 selected_ids。不要仅因为来源是官方网站就机械选择 advanced。\n"
        "- 保持价值顺序；每个编号最多出现一次。\n"
        "- 不设固定选择数量；有多少个候选真正值得读取就选择多少个，也允许 selected_ids 为空。\n"
        "- 只选择与检索目标直接相关、正文可能提供答案或一手证据的来源。判断时优先依据 retrieval_intents 中的 problem 理解真正证据需求，query 只是实际搜索字符串；不要要求候选网页同时覆盖 query 中出现的全部实体、指标或限定词。\n"
        "- 排除重复、聚合页、登录页、无关页面和仅偶然提及主题的页面。\n"
        "- 搜索摘要不能当作最终证据；被选择的 HTML 页面后续都会读取正文。\n"
        f"{outline_rules}"
        "- 没有可用来源时返回空数组。\n\n"
        f"检索模式：{retrieval_mode}\n"
        f"搜索目标：{must_answer_questions or scope_context or ['none']}\n\n"
        f"候选池：\n{json.dumps(candidate_records, ensure_ascii=False)}"
    )


def _build_admission_repair_prompt(
    *,
    final_json_error: str,
    candidate_records: list[dict[str, Any]],
    language: str = "zh",
) -> str:
    compact_candidates = [
        {
            "candidate_id": str(item.get("candidate_id", "")),
            "title": truncate(str(item.get("title", "")), 120),
            "source_domain": str(item.get("source_domain", "")),
            "content_type": str(item.get("content_type", "")),
            "retrieval_intents": list(item.get("retrieval_intents", []) or []),
        }
        for item in candidate_records
    ]
    if language == "en":
        return (
            "Repair the previous SelectURL output.\n"
            f"Parse/format error: {final_json_error or 'unknown'}\n"
            'Return only {"selected_ids":["F1","F3"],"advanced_ids":["F3"]}, with no other fields.\n'
            "selected_ids may use only candidate_id values from the pool; advanced_ids must be a subset of "
            "selected_ids; return empty arrays for both when no source is usable.\n"
            f"Candidate pool:\n{json.dumps(compact_candidates, ensure_ascii=False)}"
        )
    return (
        "修复上一次 SelectURL 输出。\n"
        f"解析/格式错误：{final_json_error or 'unknown'}\n"
        '只返回 {"selected_ids":["F1","F3"],"advanced_ids":["F3"]}，不要其他字段。\n'
        "selected_ids 只能使用候选池中的 candidate_id；advanced_ids 必须是 selected_ids 的子集；没有可用来源时两个数组都返回空数组。\n"
        f"候选池：\n{json.dumps(compact_candidates, ensure_ascii=False)}"
    )


def _normalize_admission_reviews(
    *,
    payload: dict[str, Any] | list[Any],
    candidates: dict[str, dict[str, Any]],
    node_label: str,
    retrieval_mode: str,
    path: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not isinstance(payload, dict) or "selected_ids" not in payload or "advanced_ids" not in payload:
        raise ValueError("selected_ids and advanced_ids are required.")
    raw_ids = payload.get("selected_ids")
    if not isinstance(raw_ids, list):
        raise ValueError("selected_ids must be a list.")
    raw_advanced_ids = payload.get("advanced_ids")
    if not isinstance(raw_advanced_ids, list):
        raise ValueError("advanced_ids must be a list.")
    selected_ids: list[str] = []
    for value in raw_ids:
        if not isinstance(value, str):
            raise ValueError("selected_ids must contain only candidate_id strings.")
        candidate_id = value.strip()
        if candidate_id in candidates:
            selected_ids.append(candidate_id)
        else:
            raise ValueError(f"selected_ids contains unknown candidate_id: {candidate_id}")
    selected_ids = unique_preserve_order(selected_ids)
    advanced_ids: list[str] = []
    for value in raw_advanced_ids:
        if not isinstance(value, str):
            raise ValueError("advanced_ids must contain only candidate_id strings.")
        candidate_id = value.strip()
        if candidate_id not in candidates:
            raise ValueError(f"advanced_ids contains unknown candidate_id: {candidate_id}")
        if candidate_id not in selected_ids:
            raise ValueError(f"advanced_ids must be a subset of selected_ids: {candidate_id}")
        advanced_ids.append(candidate_id)
    advanced_ids = unique_preserve_order(advanced_ids)
    advanced_set = set(advanced_ids)
    selected_set = set(selected_ids)
    reviews = [
        {
            "candidate_id": candidate_id,
            "action": "hydrate",
            "reason": "Selected by SelectURL candidate ID for full-text extraction.",
            "selecturl_rank": rank,
            "node_id": node_label,
            "retrieval_mode": retrieval_mode,
            "path": path,
            "extract_depth": "advanced" if candidate_id in advanced_set else "basic",
        }
        for rank, candidate_id in enumerate(selected_ids, start=1)
    ]
    reviews.extend(
        {
            "candidate_id": candidate_id,
            "action": "reject",
            "reason": "Not selected by SelectURL.",
            "selecturl_rank": 0,
            "node_id": node_label,
            "retrieval_mode": retrieval_mode,
            "path": path,
            "extract_depth": "basic",
        }
        for candidate_id in candidates
        if candidate_id not in selected_set
    )
    return reviews, []

def _run_single_admission_review(
    *,
    runtime: "GraphRuntime",
    candidates: dict[str, dict[str, Any]],
    node_label: str,
    retrieval_mode: str,
    must_answer_questions: list[str],
    scope_context: list[str],
    path: str,
    conservative_on_failure: bool,
    language: str = "zh",
) -> dict[str, Any]:
    candidate_records = _build_candidate_records(candidates)
    diagnostics: dict[str, Any] = {
        "repair_attempted": False,
        "repair_succeeded": False,
        "admission_action_taken": "",
        "admission_format_error": "",
        "fallback_admission_failed": False,
        "selecturl_schema_failure": False,
        "phase_status": "ok",
        "selection_outcome": "model_selection",
    }
    final_json_error = ""
    if not candidates:
        return {
            "candidate_records": candidate_records,
            "admission_reviews": [],
            "admitted_candidate_ids": [],
            "advanced_candidate_ids": [],
            "needs_reader": [],
            "coverage_gaps": ["No candidate evidence was returned for admission review."],
            "final_json_error": final_json_error,
            "diagnostics": diagnostics,
        }
    parsed_payload: dict[str, Any] | list[Any] | None = None
    normalize_error = ""

    final_prompt = _build_admission_final_prompt(
        candidate_records=candidate_records,
        node_label=node_label,
        retrieval_mode=retrieval_mode,
        must_answer_questions=must_answer_questions,
        scope_context=scope_context,
        language=language,
    )
    try:
        final_output = runtime.llm_service.complete_json("retriever", _URL_SELECTOR_SYSTEM_PROMPT, final_prompt)
        parsed_payload = _extract_json_payload(final_output)
    except Exception as exc:
        final_json_error = truncate(str(exc), 240)
        parsed_payload = None


    admission_reviews: list[dict[str, str]] | None = None
    coverage_gaps: list[str] = []
    if parsed_payload is not None:
        try:
            admission_reviews, coverage_gaps = _normalize_admission_reviews(
                payload=parsed_payload,
                candidates=candidates,
                node_label=node_label,
                retrieval_mode=retrieval_mode,
                path=path,
            )
        except Exception as exc:
            normalize_error = truncate(str(exc), 240)
            final_json_error = f"{final_json_error} | normalize_failed: {normalize_error}".strip(" |")

    if admission_reviews is None:
        diagnostics["repair_attempted"] = True
        repair_prompt = _build_admission_repair_prompt(
            final_json_error=final_json_error,
            candidate_records=candidate_records,
            language=language,
        )
        try:
            repaired_output = runtime.llm_service.complete_json("retriever", _URL_SELECTOR_SYSTEM_PROMPT, repair_prompt)
            repaired_payload = _extract_json_payload(repaired_output)
            admission_reviews, coverage_gaps = _normalize_admission_reviews(
                payload=repaired_payload,
                candidates=candidates,
                node_label=node_label,
                retrieval_mode=retrieval_mode,
                path=path,
            )
            diagnostics["repair_succeeded"] = True
        except Exception as exc:
            followup_error = truncate(str(exc), 240)
            final_json_error = f"{final_json_error} | repair_failed: {followup_error}".strip(" |")
            diagnostics["admission_format_error"] = final_json_error or "admission_output_invalid"
            admission_reviews = None

    if admission_reviews is None:
        if conservative_on_failure:
            diagnostics["fallback_admission_failed"] = True
            diagnostics["selecturl_schema_failure"] = True
            diagnostics["phase_status"] = "degraded"
            diagnostics["selection_outcome"] = "schema_failure_no_selection"
            diagnostics["admission_action_taken"] = "schema_failure_conservative"
            admission_reviews = _build_conservative_fallback_reviews(
                candidates=candidates,
                node_label=node_label,
                retrieval_mode=retrieval_mode,
                path=path,
            )
            coverage_gaps = unique_preserve_order(
                coverage_gaps
                + [
                    "Fallback admission failed; no candidate admitted without explicit admission review."
                ]
            )
        else:
            diagnostics["fallback_admission_failed"] = True
            diagnostics["selecturl_schema_failure"] = True
            diagnostics["phase_status"] = "degraded"
            diagnostics["selection_outcome"] = "schema_failure_no_selection"
            diagnostics["admission_action_taken"] = "schema_failure_reject_all"
            admission_reviews = [
                {
                    "candidate_id": candidate_id,
                    "action": "reject",
                    "reason": "Admission review output invalid after repair; default reject.",
                    "node_id": node_label,
                    "retrieval_mode": retrieval_mode,
                    "path": path,
                }
                for candidate_id in candidates
            ]
            coverage_gaps = unique_preserve_order(
                coverage_gaps
                + [
                    (
                        "Admission review output was invalid; no candidate admitted. "
                        "Run additional retrieval or retry admission review."
                    )
                ]
            )
    admitted_candidate_ids = [
        review["candidate_id"]
        for review in admission_reviews
        if review.get("action") == "admit" and review.get("candidate_id") in candidates
    ]
    needs_reader = [
        review
        for review in admission_reviews
        if review.get("action") == "hydrate" and review.get("candidate_id") in candidates
    ]
    if not admitted_candidate_ids and not needs_reader and not coverage_gaps:
        default_gap = (
            "No candidate was admitted for this retrieval step."
            if node_label == "GLOBAL"
            else f"No candidate directly answered node {node_label}'s must-answer questions."
        )
        coverage_gaps = [default_gap]

    if not diagnostics["admission_action_taken"]:
        diagnostics["admission_action_taken"] = "reviewed"
    advanced_candidate_ids = [
        review["candidate_id"]
        for review in needs_reader
        if str(review.get("extract_depth", "basic")).strip().lower() == "advanced"
    ]
    diagnostics["advanced_selected_count"] = len(advanced_candidate_ids)
    return {
        "candidate_records": candidate_records,
        "admission_reviews": admission_reviews,
        "admitted_candidate_ids": admitted_candidate_ids,
        "advanced_candidate_ids": advanced_candidate_ids,
        "needs_reader": needs_reader,
        "coverage_gaps": coverage_gaps,
        "final_json_error": final_json_error,
        "diagnostics": diagnostics,
        "selected_valid_ids": [review["candidate_id"] for review in needs_reader],
    }


def _run_admission_review(
    *,
    runtime: "GraphRuntime",
    candidates: dict[str, dict[str, Any]],
    node_label: str,
    retrieval_mode: str,
    must_answer_questions: list[str],
    scope_context: list[str],
    path: str,
    conservative_on_failure: bool,
    language: str = "zh",
) -> dict[str, Any]:
    candidate_groups: dict[str, dict[str, dict[str, Any]]] = {}
    for candidate_id, candidate in candidates.items():
        group_key = _candidate_selector_group_key(candidate, fallback=candidate_id)
        candidate_groups.setdefault(group_key, {})[candidate_id] = candidate
    grouped_candidates = list(candidate_groups.values())
    batch_count = max(1, len(grouped_candidates))
    batch_size = max((len(group) for group in grouped_candidates), default=0)
    if len(grouped_candidates) <= 1:
        payload = _run_single_admission_review(
            runtime=runtime,
            candidates=(grouped_candidates[0] if grouped_candidates else candidates),
            node_label=node_label,
            retrieval_mode=retrieval_mode,
            must_answer_questions=must_answer_questions,
            scope_context=scope_context,
            path=path,
            conservative_on_failure=conservative_on_failure,
            language=language,
        )
        diagnostics = dict(payload.get("diagnostics", {}) or {})
        diagnostics["admission_batch_count"] = batch_count
        diagnostics["admission_batch_size"] = batch_size
        diagnostics["candidate_processing_concurrency"] = max(
            1, int(runtime.config.candidate_processing_concurrency)
        )
        diagnostics["selector_mode"] = "per_retrieval_intent"
        diagnostics["admission_batch_failed_count"] = int(bool(diagnostics.get("admission_format_error")))
        payload["diagnostics"] = diagnostics
        return payload

    operations = [
        partial(
            _run_single_admission_review,
            runtime=runtime,
            candidates=group,
            node_label=node_label,
            retrieval_mode=retrieval_mode,
            must_answer_questions=must_answer_questions,
            scope_context=scope_context,
            path=path,
            conservative_on_failure=conservative_on_failure,
            language=language,
        )
        for group in grouped_candidates
    ]
    batch_payloads = _run_parallel_ordered(
        operations,
        max_workers=runtime.config.candidate_processing_concurrency,
    )

    merged_records = _build_candidate_records(candidates)
    merged_reviews: list[dict[str, str]] = []
    admitted_ids: list[str] = []
    advanced_ids: list[str] = []
    needs_reader: list[dict[str, str]] = []
    coverage_gaps: list[str] = []
    final_json_errors: list[str] = []
    admission_errors: list[str] = []
    repair_attempted = False
    repair_succeeded = False
    fallback_failed = False
    schema_failure_seen = False
    degraded_seen = False
    failed_batch_count = 0

    for batch_index, batch_payload in enumerate(batch_payloads):
        batch_diag = dict(batch_payload.get("diagnostics", {}) or {})
        repair_attempted = repair_attempted or bool(batch_diag.get("repair_attempted"))
        repair_succeeded = repair_succeeded or bool(batch_diag.get("repair_succeeded"))
        fallback_failed = fallback_failed or bool(batch_diag.get("fallback_admission_failed"))
        schema_failure_seen = schema_failure_seen or bool(batch_diag.get("selecturl_schema_failure"))
        degraded_seen = degraded_seen or str(batch_diag.get("phase_status", "ok")).strip().lower() == "degraded"
        batch_error = str(batch_diag.get("admission_format_error", "") or "").strip()
        if batch_error:
            failed_batch_count += 1
            admission_errors.append(f"batch_{batch_index + 1}: {truncate(batch_error, 180)}")
        final_error = str(batch_payload.get("final_json_error", "") or "").strip()
        if final_error:
            final_json_errors.append(f"batch_{batch_index + 1}: {truncate(final_error, 180)}")
        merged_reviews.extend(
            dict(review)
            for review in batch_payload.get("admission_reviews", [])
            if isinstance(review, dict)
        )
        admitted_ids.extend(
            str(candidate_id)
            for candidate_id in batch_payload.get("admitted_candidate_ids", [])
            if str(candidate_id).strip()
        )
        advanced_ids.extend(
            str(candidate_id)
            for candidate_id in batch_payload.get("advanced_candidate_ids", [])
            if str(candidate_id).strip()
        )
        needs_reader.extend(
            dict(review)
            for review in batch_payload.get("needs_reader", [])
            if isinstance(review, dict)
        )
        coverage_gaps.extend(
            str(gap).strip()
            for gap in batch_payload.get("coverage_gaps", [])
            if str(gap).strip()
        )

    diagnostics = {
        "repair_attempted": repair_attempted,
        "repair_succeeded": repair_succeeded,
        "fallback_admission_failed": fallback_failed,
        "admission_batch_count": batch_count,
        "admission_batch_size": batch_size,
        "candidate_processing_concurrency": max(
            1, int(runtime.config.candidate_processing_concurrency)
        ),
        "selector_mode": "per_retrieval_intent",
        "advanced_selected_count": len(unique_preserve_order(advanced_ids)),
        "selecturl_schema_failure": schema_failure_seen,
        "phase_status": "degraded" if degraded_seen or schema_failure_seen else "ok",
        "selection_outcome": "partial_schema_failure" if schema_failure_seen else "model_selection",
        "admission_batch_failed_count": failed_batch_count,
        "admission_format_error": " | ".join(admission_errors),
        # Preserve legacy diagnostic labels for existing experiment parsers/tests.
        "admission_action_taken": (
            "batched_with_schema_failures"
            if failed_batch_count
            else (
                "batched_reviewed_with_repair"
                if repair_succeeded
                else "batched_reviewed"
            )
        ),
    }
    if not admitted_ids and not coverage_gaps:
        coverage_gaps = ["No candidate was admitted across one-page admission review."]
    return {
        "candidate_records": merged_records,
        "admission_reviews": merged_reviews,
        "admitted_candidate_ids": unique_preserve_order(admitted_ids),
        "advanced_candidate_ids": unique_preserve_order(advanced_ids),
        "needs_reader": needs_reader,
        "coverage_gaps": unique_preserve_order(coverage_gaps),
        "final_json_error": " | ".join(final_json_errors),
        "diagnostics": diagnostics,
        "selected_valid_ids": [
            str(review.get("candidate_id", "")).strip()
            for review in needs_reader
            if str(review.get("candidate_id", "")).strip()
        ],
    }


def _hydration_eligibility_reason(*, candidate_id: str, candidate: dict[str, Any]) -> tuple[bool, str]:
    url = str(candidate.get("url", "")).strip()
    if not url:
        return False, f"{candidate_id} has no URL."
    if not re.match(r"^https?://", url, flags=re.IGNORECASE):
        return False, f"{candidate_id} URL is not absolute HTTP(S)."
    if _candidate_content_type(candidate) == "pdf":
        return False, "pdf_hydration_disabled"
    return True, "eligible"


def _sanitize_distillation_recommendation(value: Any) -> str:
    text = str(value).strip().lower()
    if text in {"admit", "reject", "needs_more_context"}:
        return text
    return "reject"


def _sanitize_source_quality(value: Any) -> str:
    text = str(value).strip().lower()
    if text in {"high", "medium", "low"}:
        return text
    return "low"


def _normalize_distillation_excerpts(raw_items: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_items, list):
        return []
    excerpts: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        excerpt = str(item.get("excerpt", "")).strip()
        if not excerpt:
            continue
        why_relevant = str(item.get("why_relevant", "")).strip()
        supports = str(item.get("supports", "")).strip()
        confidence_raw = item.get("confidence", 0.0)
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.0
        excerpts.append(
            {
                "excerpt": excerpt,
                "why_relevant": why_relevant,
                "supports": supports,
                "confidence": max(0.0, min(1.0, confidence)),
            }
        )
    return excerpts


def _normalize_reader_distillation(
    *,
    payload: dict[str, Any] | list[Any],
    candidate_id: str,
) -> dict[str, Any]:
    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict):
            payload = payload[0]
        else:
            raise ValueError("reader_distillation payload must be an object.")
    if not isinstance(payload, dict):
        raise ValueError("reader_distillation payload must be an object.")

    if "evidence" in payload or "summary" in payload:
        raw_evidence = payload.get("evidence", [])
        if isinstance(raw_evidence, str):
            raw_evidence = [raw_evidence]
        if not isinstance(raw_evidence, list):
            raise ValueError("evidence must be a string or list of strings.")
        evidence = unique_preserve_order(
            [str(item).strip() for item in raw_evidence if str(item).strip()]
        )
        summary = str(payload.get("summary", "")).strip()
        usable = bool(evidence and summary)
        return {
            "candidate_id": candidate_id,
            "source_quality": "medium" if usable else "low",
            "source_quality_reason": "",
            "matched_search_goals": [],
            "matched_questions": [],
            "relevant_excerpts": [
                {
                    "excerpt": excerpt,
                    "why_relevant": "",
                    "supports": "",
                    "confidence": 0.8,
                }
                for excerpt in evidence
            ],
            "direct_answer_summary": summary,
            "admission_recommendation": "admit" if usable else "reject",
            "reject_reason": "" if usable else "Evidence or summary is empty.",
            "distillation_status": "ok",
            "distillation_error": "",
            "simple_schema": True,
        }
    normalized_candidate_id = str(payload.get("candidate_id", "")).strip() or candidate_id
    matched_search_goals = unique_preserve_order(
        [
            str(item).strip()
            for item in payload.get("matched_search_goals", [])
            if str(item).strip()
        ]
    )[:6]
    matched_questions = unique_preserve_order(
        [
            str(item).strip()
            for item in payload.get("matched_questions", [])
            if str(item).strip()
        ]
    )[:6]
    relevant_excerpts = _normalize_distillation_excerpts(payload.get("relevant_excerpts", []))
    direct_answer_summary = str(payload.get("direct_answer_summary", "")).strip()
    source_quality_reason = str(payload.get("source_quality_reason", "")).strip()
    reject_reason = str(payload.get("reject_reason", "")).strip()
    recommendation = _sanitize_distillation_recommendation(payload.get("admission_recommendation"))

    if recommendation == "reject" and not reject_reason:
        reject_reason = "reader_distiller rejected this page for the current node."

    return {
        "candidate_id": normalized_candidate_id,
        "source_quality": _sanitize_source_quality(payload.get("source_quality")),
        "source_quality_reason": source_quality_reason,
        "matched_search_goals": matched_search_goals,
        "matched_questions": matched_questions,
        "relevant_excerpts": relevant_excerpts,
        "direct_answer_summary": direct_answer_summary,
        "admission_recommendation": recommendation,
        "reject_reason": reject_reason,
        "distillation_status": "ok",
        "distillation_error": "",
    }


def _distillation_to_snippet(distillation: dict[str, Any]) -> str:
    direct_answer_summary = str(distillation.get("direct_answer_summary", "")).strip()
    relevant_excerpts = [
        str(item.get("excerpt", "")).strip()
        for item in distillation.get("relevant_excerpts", [])
        if isinstance(item, dict) and str(item.get("excerpt", "")).strip()
    ]
    excerpt_preview = " | ".join(relevant_excerpts).strip()
    snippet_parts = [part for part in [direct_answer_summary, excerpt_preview] if part]
    if not snippet_parts:
        return ""
    return "\n".join(snippet_parts)


def _build_reader_distiller_prompt(
    *,
    candidate_id: str,
    candidate: dict[str, Any],
    node_label: str,
    retrieval_mode: str,
    current_node: dict[str, Any] | None,
    section_contract: dict[str, Any] | None,
    retrieval_query: str,
    retrieval_intents: list[dict[str, Any]],
    page_text: str,
    language: str = "zh",
) -> str:
    node_title = str((current_node or {}).get("title", "")).strip() or (
        ("大纲修订" if language == "zh" else "Outline revision") if node_label == "GLOBAL" else ""
    )
    section_goal = str((section_contract or {}).get("section_goal", "")).strip() or str((current_node or {}).get("goal", "")).strip()
    evidence_scope = str((section_contract or {}).get("evidence_scope", "")).strip() or str((current_node or {}).get("evidence_scope", "local")).strip()
    search_goals = [
        str(item).strip()
        for item in ((section_contract or {}).get("search_goals", []) or (current_node or {}).get("search_goals", []))
        if str(item).strip()
    ]
    must_answer_questions = [
        str(item).strip()
        for item in ((section_contract or {}).get("must_answer_questions", []) or (current_node or {}).get("open_questions", []))
        if str(item).strip()
    ]
    candidate_payload = {
        "candidate_id": candidate_id,
        "title": str(candidate.get("title", "")),
        "url": str(candidate.get("url", "")),
        "source_type": str(candidate.get("source_type", "")),
    }
    if language == "en":
        return (
            f"Node id: {node_label}\nNode title: {node_title or 'none'}\nSection goal: {section_goal or 'none'}\n"
            f"Evidence Scope: {evidence_scope or 'local'}\nRetrieval mode: {retrieval_mode}\n"
            f"Retriever original intents (target_ids, problem, query): {json.dumps(retrieval_intents or [], ensure_ascii=False)}\n"
            f"Executed retrieval query: {retrieval_query or 'none'}\nSearch goals: {json.dumps(search_goals or ['none'], ensure_ascii=False)}\n"
            f"Must-answer questions: {json.dumps(must_answer_questions or ['none'], ensure_ascii=False)}\n"
            f"Candidate source: {json.dumps(candidate_payload, ensure_ascii=False)}\n\nPage text:\n{page_text}"
        )
    return (
        f"节点 id：{node_label}\n"
        f"节点标题：{node_title or 'none'}\n"
        f"章节目标：{section_goal or 'none'}\n"
        f"Evidence Scope：{evidence_scope or 'local'}\n"
        f"检索模式：{retrieval_mode}\n"
        f"Retriever 原始检索意图（target_ids、problem、query）：{json.dumps(retrieval_intents or [], ensure_ascii=False)}\n"
        f"实际检索查询：{retrieval_query or 'none'}\n"
        f"检索目标：{json.dumps(search_goals or ['none'], ensure_ascii=False)}\n"
        f"必须回答的问题：{json.dumps(must_answer_questions or ['none'], ensure_ascii=False)}\n"
        f"候选来源：{json.dumps(candidate_payload, ensure_ascii=False)}\n\n"
        f"页面文本：\n{page_text}"
    )


def _run_reader_distillation(
    *,
    runtime: "GraphRuntime",
    candidate_id: str,
    candidate: dict[str, Any],
    page_text: str,
    node_label: str,
    retrieval_mode: str,
    current_node: dict[str, Any] | None,
    section_contract: dict[str, Any] | None,
    retrieval_query: str,
    retrieval_intents: list[dict[str, Any]],
    language: str = "zh",
) -> dict[str, Any]:
    raw_reader_char_len = len(page_text)
    distiller_input_text = truncate(
        str(page_text).strip(), max(1, int(runtime.config.reader_distiller_input_char_limit))
    )
    distiller_input_char_len = len(distiller_input_text)
    prompt = _build_reader_distiller_prompt(
        candidate_id=candidate_id,
        candidate=candidate,
        node_label=node_label,
        retrieval_mode=retrieval_mode,
        current_node=current_node,
        section_contract=section_contract,
        retrieval_query=retrieval_query,
        retrieval_intents=retrieval_intents,
        page_text=distiller_input_text,
        language=language,
    )
    system_prompt = load_prompt("reader_distiller.txt", language=language)
    last_error = ""
    last_error_type = ""
    for attempt in range(2):
        attempt_prompt = prompt
        if attempt:
            attempt_prompt = (
                ('The previous output could not be parsed. Return only {"evidence":["verbatim excerpt"],"summary":"summary"}.\n\n'
                 if language == "en" else '上一次输出无法解析。只返回 {"evidence":["原文"],"summary":"摘要"}。\n\n')
                + prompt
            )
        try:
            raw_output = runtime.llm_service.complete_json(
                "reader_distiller",
                system_prompt,
                attempt_prompt,
            )
            payload = _extract_json_payload(raw_output)
            normalized = _normalize_reader_distillation(
                payload=payload,
                candidate_id=candidate_id,
            )
            normalized["raw_reader_char_len"] = raw_reader_char_len
            normalized["distiller_input_char_len"] = distiller_input_char_len
            normalized["repair_attempted"] = bool(attempt)
            normalized["distillation_error_type"] = ""
            return normalized
        except Exception as exc:
            last_error = truncate(str(exc), 280)
            last_error_type = type(exc).__name__
    return {
        "candidate_id": candidate_id,
        "source_quality": "low",
        "source_quality_reason": "",
        "matched_search_goals": [],
        "matched_questions": [],
        "relevant_excerpts": [],
        "direct_answer_summary": "",
        "admission_recommendation": "reject",
        "reject_reason": "reader_distiller output invalid; conservative reject.",
        "distillation_status": "invalid",
        "distillation_error": last_error,
        "distillation_error_type": last_error_type,
        "raw_reader_char_len": raw_reader_char_len,
        "distiller_input_char_len": distiller_input_char_len,
        "repair_attempted": True,
    }


def _build_final_hydration_admission_prompt(
    *,
    candidate_records: list[dict[str, Any]],
    node_label: str,
    retrieval_mode: str,
    must_answer_questions: list[str],
    language: str = "zh",
) -> str:
    if language == "en":
        return (
            "Final hydration admission review.\nReturn valid JSON only.\nDo not return Markdown, explanations, or code fences.\n"
            "Use exactly this schema:\n{\n"
            '  "final_admission": [{"candidate_id":"T1","admit":true,"reason":"..."}]\n}\n'
            "Rules:\n"
            "- For each hydrated candidate, output only candidate_id, admit, and reason.\n"
            "- admit must be true or false.\n"
            "- Judge from the distilled evidence fields: relevant_excerpts, direct_answer_summary, and recommendation.\n"
            "- Set admit=true when distilled excerpts directly answer the node's must-answer questions.\n"
            "- Definitions, standards, classifications, rules, or calculation inputs count as direct Evidence when the body directly lists or explains the required content.\n"
            "- If recommendation=reject and relevant_excerpts is empty, set admit=false.\n"
            "- When the page body directly supports the node question, do not additionally require a particular database, publication type, or source format.\n"
            "- If distilled Evidence remains insufficient, set admit=false.\n"
            "- Do not output selected_candidate_ids.\n\n"
            f"Node: {node_label}\nRetrieval mode: {retrieval_mode}\n"
            f"Must-answer questions: {must_answer_questions or ['none']}\n\n"
            f"Distilled hydrated candidates:\n{json.dumps(candidate_records, ensure_ascii=False)}"
        )
    return (
        "最终 hydration 接纳审查。\n"
        "只返回合法 JSON。\n"
        "不要 Markdown、解释或代码块。\n"
        "必须使用这个 schema：\n"
        "{\n"
        '  "final_admission": [{"candidate_id":"T1","admit":true,"reason":"..."}]\n'
        "}\n"
        "规则：\n"
        "- 每个 hydrated candidate 只输出 candidate_id、admit、reason。\n"
        "- admit 必须是 true 或 false。\n"
        "- 根据 distilled evidence 字段判断：relevant_excerpts、direct_answer_summary、recommendation。\n"
        "- distilled excerpts 能直接回答节点 must-answer questions 时，admit=true。\n"
        "- 对定义、标准、分类、规则或计算输入，正文直接列出或解释所需内容即可算直接证据。\n"
        "- 如果 recommendation=reject 且 relevant_excerpts 为空，设为 admit=false。\n"
        "- 页面正文已直接支持节点问题时，不要额外要求某一种数据库、文献类型或来源形式。\n"
        "- 如果 distilled evidence 仍不足，设为 admit=false。\n"
        "- 不要输出 selected_candidate_ids。\n\n"
        f"节点：{node_label}\n"
        f"检索模式：{retrieval_mode}\n"
        f"必须回答的问题：{must_answer_questions or ['none']}\n\n"
        f"已 distilled 的 hydrated candidates：\n{json.dumps(candidate_records, ensure_ascii=False)}"
    )

def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    return None


def _normalize_final_admission_reviews(
    *,
    payload: dict[str, Any] | list[Any],
    candidate_ids: list[str],
    basis_by_id: dict[str, str],
    node_label: str,
    retrieval_mode: str,
    path: str,
) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        raw_reviews = payload
    else:
        raw_reviews = payload.get("final_admission")
        if raw_reviews is None:
            raw_reviews = payload.get("reviews")
        if raw_reviews is None:
            raw_reviews = payload.get("candidate_reviews")

    if not isinstance(raw_reviews, list):
        raise ValueError("final_admission must be a list.")

    by_id: dict[str, dict[str, Any]] = {}
    allowed = set(candidate_ids)
    for item in raw_reviews:
        if not isinstance(item, dict):
            continue
        candidate_id = str(item.get("candidate_id", "")).strip()
        if candidate_id not in allowed:
            continue
        admit = _coerce_bool(item.get("admit"))
        if admit is None:
            continue
        by_id[candidate_id] = {
            "candidate_id": candidate_id,
            "admit": bool(admit),
            "reason": str(item.get("reason", "")).strip() or "No reason provided.",
            "basis": str(basis_by_id.get(candidate_id, "snippet")),
            "node_id": node_label,
            "retrieval_mode": retrieval_mode,
            "path": path,
        }

    normalized: list[dict[str, Any]] = []
    for candidate_id in candidate_ids:
        if candidate_id in by_id:
            normalized.append(by_id[candidate_id])
        else:
            normalized.append(
                {
                    "candidate_id": candidate_id,
                    "admit": False,
                    "reason": "Missing final admission entry; default admit=false.",
                    "basis": str(basis_by_id.get(candidate_id, "snippet")),
                    "node_id": node_label,
                    "retrieval_mode": retrieval_mode,
                    "path": path,
                }
            )
    return normalized


def _hydrate_and_distill_one_candidate(
    *,
    runtime: "GraphRuntime",
    review: dict[str, str],
    candidates: dict[str, dict[str, Any]],
    node_label: str,
    retrieval_mode: str,
    current_node: dict[str, Any] | None,
    section_contract: dict[str, Any] | None,
    hydrated_failed_intent_set: set[str],
    final_admit_false_intent_set: set[str],
    admitted_intent_set: set[str],
    outline_round: int = 0,
    language: str = "zh",
) -> dict[str, Any]:
    """Fetch and distill exactly one candidate page in one worker."""
    candidate_id = str(review.get("candidate_id", "")).strip()
    source_candidate = candidates.get(candidate_id)
    if not source_candidate:
        missing_reason = "Candidate not found in hydration pool."
        return {
            "candidate_id": candidate_id,
            "candidate": None,
            "hydration_status": "skipped",
            "hydrated_record": {
                "candidate_id": candidate_id,
                "url": "",
                "status": "skipped",
                "reason": missing_reason,
                "error": missing_reason,
            },
            "distillation": None,
            "memory_action": "",
            "normalized_url": "",
            "read_intent_key": "",
            "memory_skipped": False,
        }

    candidate = copy.deepcopy(source_candidate)
    url = str(candidate.get("url", "")).strip()
    normalized_url = normalize_url(url)
    read_intent_key = _candidate_read_intent_key(candidate)
    raw_metadata = dict(candidate.get("raw_metadata", {}) or {})
    extract_depth = str(review.get("extract_depth", "basic") or "basic").strip().lower()
    if extract_depth not in {"basic", "advanced"}:
        extract_depth = "basic"
    raw_metadata["selecturl_extract_depth"] = extract_depth
    original_snippet = str(candidate.get("snippet", ""))
    raw_metadata["original_snippet"] = original_snippet
    provider = str(raw_metadata.get("provider", "")).strip().lower()
    hydrate_source = "tavily_extract" if provider in {"tavily", "tavily_search"} else "jina_reader"
    raw_metadata["hydrate_source"] = hydrate_source
    eligible, eligibility_reason = _hydration_eligibility_reason(
        candidate_id=candidate_id,
        candidate=candidate,
    )
    if not eligible:
        raw_metadata["hydrated"] = False
        raw_metadata["hydrate_status"] = "skipped"
        raw_metadata["hydrate_error"] = eligibility_reason
        candidate["raw_metadata"] = raw_metadata
        return {
            "candidate_id": candidate_id,
            "candidate": candidate,
            "hydration_status": "skipped",
            "hydrated_record": {
                "candidate_id": candidate_id,
                "url": url,
                "status": "skipped",
                "processing_status": "pdf_skipped" if eligibility_reason == "pdf_hydration_disabled" else "skipped",
                "content_type": _candidate_content_type(candidate),
                "skip_reason": eligibility_reason,
                "reason": eligibility_reason,
                "error": eligibility_reason,
                "extraction_status": "pdf_skipped" if eligibility_reason == "pdf_hydration_disabled" else "not_started",
                "reader_started": False,
            },
            "distillation": None,
            "memory_action": "",
            "normalized_url": normalized_url,
            "read_intent_key": read_intent_key,
            "memory_skipped": False,
        }

    if read_intent_key and (
        read_intent_key in hydrated_failed_intent_set
        or read_intent_key in final_admit_false_intent_set
        or read_intent_key in admitted_intent_set
    ):
        if read_intent_key in admitted_intent_set:
            reason = "This exact URL + retrieval intent was already admitted; skipping repeated hydration."
            memory_status = "memory_skip_admitted"
        else:
            reason = "This exact URL + retrieval intent previously failed or was rejected."
            memory_status = "memory_skip"
        raw_metadata["hydrated"] = False
        raw_metadata["hydrate_status"] = memory_status
        raw_metadata["hydrate_error"] = reason
        candidate["raw_metadata"] = raw_metadata
        return {
            "candidate_id": candidate_id,
            "candidate": candidate,
            "hydration_status": memory_status,
            "hydrated_record": {
                "candidate_id": candidate_id,
                "url": url,
                "status": "skipped",
                "reason": reason,
                "error": reason,
            },
            "distillation": None,
            "memory_action": "",
            "normalized_url": normalized_url,
            "read_intent_key": read_intent_key,
            "memory_skipped": True,
        }

    reader_label = "Tavily Extract" if hydrate_source == "tavily_extract" else "Jina Reader"
    try:
        retrieval_query = str(raw_metadata.get("retrieval_query", "")).strip()
        retrieval_intents = _retrieval_intents_from_metadata(raw_metadata)
        text_cache_status = "miss"
        cached_reader_payload = _read_evidence_text_cache(runtime, url)
        if cached_reader_payload:
            reader_page_text = str(cached_reader_payload.get("text", "")).strip()
            text_cache_status = "hit"
            _attach_evidence_text_cache_metadata(
                raw_metadata,
                cached_reader_payload,
                status=text_cache_status,
            )
        else:
            if hydrate_source == "tavily_extract":
                reader = TavilyExtractTool(
                    api_key=runtime.config.tavily_api_key,
                    verbose_console=runtime.config.verbose_console,
                )
                reader_payload = reader.run(
                    target_url=url,
                    max_chars=max(1, int(runtime.config.reader_distiller_input_char_limit)),
                    query=retrieval_query,
                    chunks_per_source=5,
                    extract_depth=extract_depth,
                )
            else:
                reader = JinaReaderTool(
                    api_key=runtime.config.jina_api_key,
                    verbose_console=runtime.config.verbose_console,
                )
                reader_payload = reader.run(
                    target_url=url,
                    max_chars=max(1, int(runtime.config.reader_distiller_input_char_limit)),
                )
            reader_page_text = truncate(
                str(reader_payload.get("text_preview", "")).strip(),
                max(1, int(runtime.config.reader_distiller_input_char_limit)),
            )
            written_cache_payload = _write_evidence_text_cache(
                runtime,
                url=url,
                text=reader_page_text,
                source=hydrate_source,
                query=retrieval_query,
                candidate_id=candidate_id,
                outline_round=outline_round,
            )
            if written_cache_payload:
                text_cache_status = "written"
                _attach_evidence_text_cache_metadata(
                    raw_metadata,
                    written_cache_payload,
                    status=text_cache_status,
                )

        hydrated_text_preview = truncate(reader_page_text, _HYDRATED_TEXT_PREVIEW_LIMIT)
        distillation = _run_reader_distillation(
            runtime=runtime,
            candidate_id=candidate_id,
            candidate=candidate,
            page_text=reader_page_text,
            node_label=node_label,
            retrieval_mode=retrieval_mode,
            current_node=current_node,
            section_contract=section_contract,
            retrieval_query=retrieval_query,
            retrieval_intents=retrieval_intents,
            language=language,
        )
        distilled_snippet = _distillation_to_snippet(distillation)
        if distilled_snippet:
            candidate["snippet"] = distilled_snippet
        raw_metadata["hydrated"] = True
        raw_metadata["hydrate_status"] = "hydrated"
        raw_metadata["hydrate_error"] = ""
        raw_metadata["hydrated_text_preview"] = hydrated_text_preview
        raw_metadata["reader_distillation"] = {
            "candidate_id": str(distillation.get("candidate_id", candidate_id)).strip() or candidate_id,
            "source_quality": str(distillation.get("source_quality", "")),
            "source_quality_reason": str(distillation.get("source_quality_reason", "")),
            "matched_search_goals": list(distillation.get("matched_search_goals", [])),
            "matched_questions": list(distillation.get("matched_questions", [])),
            "relevant_excerpts": list(distillation.get("relevant_excerpts", [])),
            "direct_answer_summary": str(distillation.get("direct_answer_summary", "")),
            "admission_recommendation": str(distillation.get("admission_recommendation", "reject")),
            "reject_reason": str(distillation.get("reject_reason", "")),
            "distillation_status": str(distillation.get("distillation_status", "invalid")),
            "distillation_error": str(distillation.get("distillation_error", "")),
            "distillation_error_type": str(distillation.get("distillation_error_type", "")),
            "raw_reader_char_len": int(distillation.get("raw_reader_char_len", len(reader_page_text)) or 0),
            "distiller_input_char_len": int(distillation.get("distiller_input_char_len", len(reader_page_text)) or 0),
            "simple_schema": bool(distillation.get("simple_schema", False)),
            "repair_attempted": bool(distillation.get("repair_attempted", False)),
        }
        raw_metadata["evidence"] = [
            str(item.get("excerpt", "")).strip()
            for item in distillation.get("relevant_excerpts", [])
            if isinstance(item, dict) and str(item.get("excerpt", "")).strip()
        ]
        raw_metadata["summary"] = str(distillation.get("direct_answer_summary", "")).strip()
        candidate["raw_metadata"] = raw_metadata
        return {
            "candidate_id": candidate_id,
            "candidate": candidate,
            "hydration_status": "hydrated",
            "hydrated_record": {
                "candidate_id": candidate_id,
                "url": url,
                "status": "hydrated",
                "reason": (
                    "Hydrated from evidence text cache."
                    if text_cache_status == "hit"
                    else f"Hydrated via {reader_label}."
                ),
                "hydrated_text_preview": hydrated_text_preview,
                "text_cache_status": text_cache_status,
                "text_cache_path": str(raw_metadata.get("text_cache_path", "")),
                "saved_content_path": str(raw_metadata.get("text_cache_path", "")),
                "content_type": "html",
                "extract_depth": extract_depth,
                "processing_status": "reader_completed",
                "skip_reason": "",
                "extraction_status": "succeeded",
                "extracted_char_count": len(reader_page_text),
                "reader_started": True,
                "reader_status": str(distillation.get("distillation_status", "invalid")),
                "reader_error_type": str(distillation.get("distillation_error_type", "")),
                "distillation_status": str(distillation.get("distillation_status", "invalid")),
                "admission_recommendation": str(distillation.get("admission_recommendation", "reject")),
            },
            "distillation": dict(distillation),
            "memory_action": "hydrated_success",
            "normalized_url": normalized_url,
            "read_intent_key": read_intent_key,
            "memory_skipped": False,
        }
    except Exception as exc:
        hydrate_error = truncate(str(exc), 280)
        raw_metadata["hydrated"] = False
        raw_metadata["hydrate_status"] = "hydrate_failed"
        raw_metadata["hydrate_error"] = hydrate_error
        candidate["raw_metadata"] = raw_metadata
        return {
            "candidate_id": candidate_id,
            "candidate": candidate,
            "hydration_status": "hydrate_failed",
            "hydrated_record": {
                "candidate_id": candidate_id,
                "url": url,
                "status": "hydrate_failed",
                "content_type": "html",
                "extract_depth": extract_depth,
                "processing_status": "extraction_failed",
                "skip_reason": "",
                "extraction_status": "failed",
                "extraction_error_type": type(exc).__name__,
                "extracted_char_count": 0,
                "reader_started": False,
                "reader_status": "not_started",
                "reason": f"{reader_label} failed for this candidate.",
                "error": hydrate_error,
            },
            "distillation": None,
            "memory_action": "hydrated_failed",
            "normalized_url": normalized_url,
            "read_intent_key": read_intent_key,
            "memory_skipped": False,
        }


def _run_single_final_admission_review(
    *,
    runtime: "GraphRuntime",
    candidate_record: dict[str, Any],
    candidate_id: str,
    basis_by_id: dict[str, str],
    node_label: str,
    retrieval_mode: str,
    must_answer_questions: list[str],
    path: str,
    language: str = "zh",
) -> dict[str, Any]:
    """Run final admission for exactly one distilled page."""
    final_prompt = _build_final_hydration_admission_prompt(
        candidate_records=[candidate_record],
        node_label=node_label,
        retrieval_mode=retrieval_mode,
        must_answer_questions=must_answer_questions,
        language=language,
    )
    try:
        final_output = runtime.llm_service.complete_json(
            "retriever",
            _TOOL_MODE_SYSTEM_PROMPT,
            final_prompt,
        )
        final_payload = _extract_json_payload(final_output)
        decisions = _normalize_final_admission_reviews(
            payload=final_payload,
            candidate_ids=[candidate_id],
            basis_by_id=basis_by_id,
            node_label=node_label,
            retrieval_mode=retrieval_mode,
            path=path,
        )
        return {"decision": decisions[0], "error": ""}
    except Exception as exc:
        return {
            "decision": {
                "candidate_id": candidate_id,
                "admit": False,
                "reason": "Final admission output invalid; default admit=false.",
                "basis": str(basis_by_id.get(candidate_id, "distilled_excerpts")),
                "node_id": node_label,
                "retrieval_mode": retrieval_mode,
                "path": path,
            },
            "error": truncate(str(exc), 260),
        }


def _run_hydration_and_final_admission(
    *,
    runtime: "GraphRuntime",
    candidates: dict[str, dict[str, Any]],
    admission_reviews: list[dict[str, str]],
    admitted_candidate_ids: list[str],
    node_label: str,
    retrieval_mode: str,
    must_answer_questions: list[str],
    path: str,
    current_node: dict[str, Any] | None = None,
    section_contract: dict[str, Any] | None = None,
    node_memory_entry: dict[str, list[str]] | None = None,
    outline_round: int = 0,
    language: str = "zh",
) -> dict[str, Any]:
    hydrate_reviews = [
        review
        for review in admission_reviews
        if str(review.get("action", "")).strip().lower() == "hydrate"
    ]
    final_admission_records: list[dict[str, Any]] = [
        {
            "candidate_id": candidate_id,
            "admit": True,
            "reason": "Initial admission review set action=admit from snippet/abstract.",
            "basis": "snippet",
            "node_id": node_label,
            "retrieval_mode": retrieval_mode,
            "path": path,
        }
        for candidate_id in admitted_candidate_ids
        if candidate_id in candidates
    ]
    hydrated_candidates: list[dict[str, Any]] = []
    final_admission_format_errors: list[str] = []
    coverage_gaps: list[str] = []
    hydrated_candidate_ids: list[str] = []
    hydration_status_by_id: dict[str, str] = {}
    reader_distillations: list[dict[str, Any]] = []
    memory_skipped_hydration_count = 0
    node_memory = _coerce_node_retrieval_memory_entry(node_memory_entry)
    hydrated_failed_intent_set = set(node_memory["hydrated_failed_intents"])
    final_admit_false_intent_set = set(node_memory["final_admit_false_intents"])
    admitted_intent_set = set(node_memory["admitted_intents"])

    operations = [
        partial(
            _hydrate_and_distill_one_candidate,
            runtime=runtime,
            review=review,
            candidates=candidates,
            node_label=node_label,
            retrieval_mode=retrieval_mode,
            current_node=current_node,
            section_contract=section_contract,
            hydrated_failed_intent_set=hydrated_failed_intent_set,
            final_admit_false_intent_set=final_admit_false_intent_set,
            admitted_intent_set=admitted_intent_set,
            outline_round=outline_round,
            language=language,
        )
        for review in hydrate_reviews
    ]
    hydration_results = _run_parallel_ordered(
        operations,
        max_workers=runtime.config.candidate_processing_concurrency,
    )

    for result in hydration_results:
        candidate_id = str(result.get("candidate_id", "")).strip()
        candidate = result.get("candidate")
        if candidate_id and isinstance(candidate, dict):
            candidates[candidate_id] = candidate
        hydration_status = str(result.get("hydration_status", "skipped")).strip() or "skipped"
        hydration_status_by_id[candidate_id] = hydration_status
        hydrated_record = result.get("hydrated_record")
        if isinstance(hydrated_record, dict):
            hydrated_candidates.append(dict(hydrated_record))
        distillation = result.get("distillation")
        if isinstance(distillation, dict):
            reader_distillations.append(dict(distillation))
        normalized_url = str(result.get("normalized_url", "")).strip()
        read_intent_key = str(result.get("read_intent_key", "")).strip()
        memory_action = str(result.get("memory_action", "")).strip()
        if hydration_status == "hydrated":
            hydrated_candidate_ids.append(candidate_id)
        if bool(result.get("memory_skipped", False)):
            memory_skipped_hydration_count += 1
        if normalized_url and memory_action == "hydrated_success":
            node_memory["hydrated_success_urls"] = unique_preserve_order(
                node_memory["hydrated_success_urls"] + [normalized_url]
            )
            if read_intent_key:
                node_memory["hydrated_success_intents"] = unique_preserve_order(
                    node_memory["hydrated_success_intents"] + [read_intent_key]
                )
        elif normalized_url and memory_action == "hydrated_failed":
            node_memory["hydrated_failed_urls"] = unique_preserve_order(
                node_memory["hydrated_failed_urls"] + [normalized_url]
            )
            if read_intent_key:
                node_memory["hydrated_failed_intents"] = unique_preserve_order(
                    node_memory["hydrated_failed_intents"] + [read_intent_key]
                )
                hydrated_failed_intent_set.add(read_intent_key)

    basis_by_id: dict[str, str] = {}
    for record in hydrated_candidates:
        candidate_id = str(record.get("candidate_id", "")).strip()
        status = str(record.get("status", "")).strip()
        if status == "hydrated":
            basis_by_id[candidate_id] = "distilled_excerpts"
        elif status == "hydrate_failed":
            basis_by_id[candidate_id] = "hydrate_failed"
        elif hydration_status_by_id.get(candidate_id) == "memory_skip_admitted":
            basis_by_id[candidate_id] = "memory_skip_admitted"
        elif hydration_status_by_id.get(candidate_id) == "memory_skip":
            basis_by_id[candidate_id] = "memory_skip"
        else:
            basis_by_id[candidate_id] = "snippet"

    non_hydrated_hydrate_ids = [
        str(review.get("candidate_id", "")).strip()
        for review in hydrate_reviews
        if str(review.get("candidate_id", "")).strip()
        and str(review.get("candidate_id", "")).strip() not in hydrated_candidate_ids
    ]
    for candidate_id in non_hydrated_hydrate_ids:
        basis = str(basis_by_id.get(candidate_id, "snippet"))
        if basis == "memory_skip_admitted":
            admit = True
            reason = "URL was already admitted for this node; reusing prior admission decision."
        else:
            admit = False
            reason = (
                "URL previously failed or was rejected for this node."
                if basis == "memory_skip"
                else "Hydration was not completed; candidate cannot be admitted without explicit final admission review."
            )
        final_admission_records.append(
            {
                "candidate_id": candidate_id,
                "admit": admit,
                "reason": reason,
                "basis": basis,
                "node_id": node_label,
                "retrieval_mode": retrieval_mode,
                "path": path,
            }
        )

    if hydrated_candidate_ids:
        distillation_by_id = {
            str(item.get("candidate_id", "")).strip(): item
            for item in reader_distillations
            if str(item.get("candidate_id", "")).strip()
        }
        hydrated_pool: list[dict[str, Any]] = []
        for candidate_id in hydrated_candidate_ids:
            candidate = candidates[candidate_id]
            distillation = dict(distillation_by_id.get(candidate_id, {}))
            hydrated_pool.append(
                {
                    "candidate_id": candidate_id,
                    "title": str(candidate.get("title", "")),
                    "url": str(candidate.get("url", "")),
                    "source_type": str(candidate.get("source_type", "")),
                    "source_quality": str(distillation.get("source_quality", "low")),
                    "source_quality_reason": str(distillation.get("source_quality_reason", "")),
                    "matched_search_goals": list(distillation.get("matched_search_goals", [])),
                    "matched_questions": list(distillation.get("matched_questions", [])),
                    "direct_answer_summary": str(distillation.get("direct_answer_summary", "")),
                    "relevant_excerpts": list(distillation.get("relevant_excerpts", [])),
                    "admission_recommendation": str(distillation.get("admission_recommendation", "reject")),
                    "reject_reason": str(distillation.get("reject_reason", "")),
                    "distillation_status": str(distillation.get("distillation_status", "invalid")),
                }
            )
        simple_candidate_ids = [
            candidate_id
            for candidate_id in hydrated_candidate_ids
            if bool(distillation_by_id.get(candidate_id, {}).get("simple_schema", False))
        ]
        simple_candidate_id_set = set(simple_candidate_ids)
        legacy_candidate_ids = [
            candidate_id
            for candidate_id in hydrated_candidate_ids
            if candidate_id not in simple_candidate_id_set
        ]
        hydrated_decisions: list[dict[str, Any]] = []
        for candidate_id in simple_candidate_ids:
            distillation = distillation_by_id[candidate_id]
            evidence = [
                item
                for item in distillation.get("relevant_excerpts", [])
                if isinstance(item, dict) and str(item.get("excerpt", "")).strip()
            ]
            summary = str(distillation.get("direct_answer_summary", "")).strip()
            admit = bool(
                str(distillation.get("distillation_status", "")).lower() == "ok"
                and evidence
                and summary
            )
            hydrated_decisions.append(
                {
                    "candidate_id": candidate_id,
                    "admit": admit,
                    "reason": (
                        "Evidence extractor returned evidence and summary."
                        if admit
                        else "Evidence extractor returned no usable evidence and summary."
                    ),
                    "basis": str(basis_by_id.get(candidate_id, "distilled_excerpts")),
                    "node_id": node_label,
                    "retrieval_mode": retrieval_mode,
                    "path": path,
                }
            )

        if legacy_candidate_ids:
            hydrated_pool_by_id = {
                str(item.get("candidate_id", "")): item
                for item in hydrated_pool
            }
            admission_operations = [
                partial(
                    _run_single_final_admission_review,
                    runtime=runtime,
                    candidate_record=hydrated_pool_by_id[candidate_id],
                    candidate_id=candidate_id,
                    basis_by_id=basis_by_id,
                    node_label=node_label,
                    retrieval_mode=retrieval_mode,
                    must_answer_questions=must_answer_questions,
                    path=path,
                    language=language,
                )
                for candidate_id in legacy_candidate_ids
            ]
            final_results = _run_parallel_ordered(
                admission_operations,
                max_workers=runtime.config.candidate_processing_concurrency,
            )
            for result in final_results:
                decision = result.get("decision")
                if isinstance(decision, dict):
                    hydrated_decisions.append(dict(decision))
                error = str(result.get("error", "")).strip()
                if error:
                    final_admission_format_errors.append(error)
            if final_admission_format_errors:
                coverage_gaps.append(
                    "Final admission after hydration failed to parse for one or more pages."
                )

        for decision in hydrated_decisions:
            candidate_id = str(decision.get("candidate_id", "")).strip()
            if not candidate_id:
                continue
            distillation = distillation_by_id.get(candidate_id, {})
            recommendation = _sanitize_distillation_recommendation(
                distillation.get("admission_recommendation")
            )
            excerpt_count = len(
                [
                    item
                    for item in distillation.get("relevant_excerpts", [])
                    if isinstance(item, dict) and str(item.get("excerpt", "")).strip()
                ]
            )
            distillation_status = str(
                distillation.get("distillation_status", "invalid")
            ).strip().lower()
            if distillation_status != "ok":
                decision["admit"] = False
                decision["reason"] = "reader_distiller output invalid; conservative reject."
            elif recommendation == "reject" and excerpt_count == 0:
                decision["admit"] = False
                decision["reason"] = (
                    str(distillation.get("reject_reason", "")).strip()
                    or "Distilled evidence is insufficient for this node."
                )
        final_admission_records.extend(hydrated_decisions)

    hydrated_admit_ids = [
        str(item.get("candidate_id", "")).strip()
        for item in final_admission_records
        if bool(item.get("admit"))
        and str(item.get("basis", "")) in {"distilled_excerpts", "hydrated_text"}
    ]
    memory_reuse_admit_ids = [
        str(item.get("candidate_id", "")).strip()
        for item in final_admission_records
        if bool(item.get("admit")) and str(item.get("basis", "")) == "memory_skip_admitted"
    ]
    final_admitted_candidate_ids = unique_preserve_order(
        [
            str(candidate_id).strip()
            for candidate_id in admitted_candidate_ids
            + hydrated_admit_ids
            + memory_reuse_admit_ids
            if str(candidate_id).strip() and str(candidate_id).strip() in candidates
        ]
    )
    remaining_needs_reader = [
        {
            "candidate_id": str(review.get("candidate_id", "")).strip(),
            "action": "hydrate",
            "reason": str(review.get("reason", "")).strip(),
            "node_id": node_label,
            "retrieval_mode": retrieval_mode,
            "path": path,
            "hydrate_status": hydration_status_by_id.get(
                str(review.get("candidate_id", "")).strip(), "skipped"
            ),
        }
        for review in hydrate_reviews
        if str(review.get("candidate_id", "")).strip()
        and str(review.get("candidate_id", "")).strip()
        not in final_admitted_candidate_ids
    ]
    for item in final_admission_records:
        candidate_id = str(item.get("candidate_id", "")).strip()
        if not candidate_id:
            continue
        candidate = candidates.get(candidate_id, {})
        normalized_url = normalize_url(str(candidate.get("url", "")))
        read_intent_key = _candidate_read_intent_key(candidate)
        if not normalized_url:
            continue
        if bool(item.get("admit")):
            node_memory["admitted_urls"] = unique_preserve_order(
                node_memory["admitted_urls"] + [normalized_url]
            )
            if read_intent_key:
                node_memory["admitted_intents"] = unique_preserve_order(
                    node_memory["admitted_intents"] + [read_intent_key]
                )
                admitted_intent_set.add(read_intent_key)
        else:
            node_memory["final_admit_false_urls"] = unique_preserve_order(
                node_memory["final_admit_false_urls"] + [normalized_url]
            )
            if read_intent_key:
                node_memory["final_admit_false_intents"] = unique_preserve_order(
                    node_memory["final_admit_false_intents"] + [read_intent_key]
                )
                final_admit_false_intent_set.add(read_intent_key)
    for key in node_memory:
        normalized_items: list[str] = []
        for item in node_memory.get(key, []):
            normalized_item = normalize_url(str(item)) if key.endswith("_urls") else str(item).strip()
            if normalized_item:
                normalized_items.append(normalized_item)
        node_memory[key] = unique_preserve_order(normalized_items)

    distillation_by_id_for_records = {
        str(item.get("candidate_id", "")): item for item in reader_distillations if isinstance(item, dict)
    }
    hydrated_by_id = {
        str(item.get("candidate_id", "")): item for item in hydrated_candidates if isinstance(item, dict)
    }
    page_read_records: list[dict[str, Any]] = []
    for fallback_rank, review in enumerate(hydrate_reviews, start=1):
        candidate_id = str(review.get("candidate_id", ""))
        candidate = candidates.get(candidate_id, {})
        metadata = dict(candidate.get("raw_metadata", {}) or {})
        hydrated = dict(hydrated_by_id.get(candidate_id, {}) or {})
        distillation = dict(distillation_by_id_for_records.get(candidate_id, {}) or {})
        page_read_records.append({
            "outline_round": max(0, int(outline_round)),
            "candidate_id": candidate_id,
            "source_query": str(metadata.get("retrieval_query", "")),
            "retrieval_intents": _retrieval_intents_from_metadata(metadata),
            "url": str(candidate.get("url", "")),
            "title": str(candidate.get("title", "")),
            "domain": urlparse(str(candidate.get("url", ""))).netloc.lower(),
            "content_type": str(hydrated.get("content_type") or _candidate_content_type(candidate)),
            "extract_depth": str(
                hydrated.get("extract_depth")
                or metadata.get("selecturl_extract_depth", "basic")
                or "basic"
            ),
            "selected_by_selecturl": True,
            "selecturl_rank": int(review.get("selecturl_rank", fallback_rank) or fallback_rank),
            "processing_status": str(hydrated.get("processing_status", hydrated.get("status", "not_started"))),
            "skip_reason": str(hydrated.get("skip_reason", "")),
            "extraction_status": str(hydrated.get("extraction_status", "not_started")),
            "extraction_error_type": str(hydrated.get("extraction_error_type", "")),
            "extracted_char_count": int(hydrated.get("extracted_char_count", 0) or 0),
            "reader_started": bool(hydrated.get("reader_started", False)),
            "reader_status": str(hydrated.get("reader_status", "not_started")),
            "reader_error_type": str(hydrated.get("reader_error_type") or distillation.get("distillation_error_type", "")),
            "distilled_summary": str(distillation.get("direct_answer_summary", "")),
            "distilled_evidence_count": len(distillation.get("relevant_excerpts", []) or []),
            "admitted_evidence_ids": [],
            "saved_content_path": str(hydrated.get("saved_content_path", "")),
            "created_at": datetime.now(timezone.utc).isoformat(),
        })

    distillation_count = len(reader_distillations)
    distillation_admit_recommendation_count = sum(
        1
        for item in reader_distillations
        if _sanitize_distillation_recommendation(item.get("admission_recommendation")) == "admit"
    )
    distillation_reject_count = sum(
        1
        for item in reader_distillations
        if _sanitize_distillation_recommendation(item.get("admission_recommendation")) == "reject"
    )
    distillation_invalid_count = sum(
        1
        for item in reader_distillations
        if str(item.get("distillation_status", "")).strip().lower() != "ok"
    )
    hydrated_success_count = sum(
        1 for item in hydrated_candidates if str(item.get("status", "")).strip() == "hydrated"
    )
    hydrated_skipped_count = sum(
        1 for item in hydrated_candidates if str(item.get("status", "")).strip() == "skipped"
    )
    hydrated_failed_count = sum(
        1
        for item in hydrated_candidates
        if str(item.get("status", "")).strip() == "hydrate_failed"
    )
    return {
        "final_admitted_candidate_ids": final_admitted_candidate_ids,
        "needs_reader": remaining_needs_reader,
        "hydrated_candidates": hydrated_candidates,
        "reader_distillations": reader_distillations,
        "final_admission": final_admission_records,
        "final_admission_format_error": " | ".join(final_admission_format_errors),
        "coverage_gaps": coverage_gaps,
        "node_memory_entry": node_memory,
        "memory_skipped_hydration_count": memory_skipped_hydration_count,
        "candidate_processing_concurrency": max(
            1, int(runtime.config.candidate_processing_concurrency)
        ),
        "distillation_count": distillation_count,
        "distillation_admit_recommendation_count": distillation_admit_recommendation_count,
        "distillation_reject_count": distillation_reject_count,
        "distillation_invalid_count": distillation_invalid_count,
        "hydrated_success_count": hydrated_success_count,
        "hydrated_skipped_count": hydrated_skipped_count,
        "hydrated_failed_count": hydrated_failed_count,
        "page_read_records": page_read_records,
        "pdf_skipped_count": sum(1 for item in page_read_records if item.get("extraction_status") == "pdf_skipped"),
        "extraction_started_count": sum(1 for item in page_read_records if item.get("extraction_status") in {"succeeded", "failed"}),
        "extraction_succeeded_count": sum(1 for item in page_read_records if item.get("extraction_status") == "succeeded"),
        "extract_failed_count": sum(1 for item in page_read_records if item.get("extraction_status") == "failed"),
        "page_read_count": sum(1 for item in page_read_records if item.get("reader_started")),
        "reader_completed_count": sum(1 for item in page_read_records if item.get("reader_started") and item.get("reader_status") in {"ok", "invalid"}),
    }


def _research_time_context(state: "ReportState") -> tuple[str, int]:
    research_current_date = str(state.get("research_current_date", "")).strip()
    research_current_year = int(state.get("research_current_year", 0) or 0)
    if not research_current_date or research_current_year <= 0:
        research_now = datetime.now().astimezone()
        research_current_date = research_now.date().isoformat()
        research_current_year = research_now.year
    return research_current_date, research_current_year


def _previous_written_sections_context(state: "ReportState", current_node_id: str) -> str:
    drafts = state.get("draft_sections", {}) or {}
    sections: list[str] = []
    for node in state.get("outline_nodes", []) or []:
        node_id = str(node.get("node_id", "")).strip()
        if not node_id:
            continue
        if node_id == current_node_id:
            break
        draft = str(drafts.get(node_id, "")).strip()
        if not draft:
            continue
        title = str(node.get("title", "")).strip() or node_id
        sections.append(f"[{node_id}] {title}\n{draft}")
    return "\n\n".join(sections) or "- none"


def _node_writing_progress(state: "ReportState", current_node_id: str) -> tuple[int, int, int]:
    execution_node_ids = [
        str(node.get("node_id", "")).strip()
        for node in state.get("outline_nodes", []) or []
        if bool(node.get("is_leaf", True)) and str(node.get("node_id", "")).strip()
    ]
    execution_node_id_set = set(execution_node_ids)
    terminal_node_ids = {
        str(node_id).strip()
        for node_id in (list(state.get("locked_node_ids", []) or []) + list(state.get("blocked_node_ids", []) or []))
        if str(node_id).strip() in execution_node_id_set
    }
    total_nodes = len(execution_node_ids)
    completed_nodes = len(terminal_node_ids)
    remaining_nodes = len([
        node_id
        for node_id in execution_node_ids
        if node_id != current_node_id and node_id not in terminal_node_ids
    ])
    return total_nodes, completed_nodes, remaining_nodes


def _node_phase_budget_status(
    *, runtime: "GraphRuntime", state: "ReportState", retrieval_mode: str
) -> tuple[int, int, int]:
    summary = _sanitize_retrieval_usage_summary(state.get("retrieval_usage_summary"))
    if retrieval_mode == "targeted":
        total = max(0, int(runtime.config.max_tavily_calls_postwrite))
        used = max(0, int(summary.get("postwrite_tavily_call_count", 0)))
    else:
        total = max(0, int(runtime.config.max_tavily_calls_prewrite))
        used = max(0, int(summary.get("prewrite_tavily_call_count", 0)))
    return total, used, max(0, total - used)


def _format_node_evidence_snippets(evidence_cards: list[dict], language: str = "zh") -> str:
    lines: list[str] = []
    for card in evidence_cards:
        source_id = str(card.get("source_id", "")).strip()
        snippet = str(card.get("snippet", "")).strip()
        if not source_id:
            continue
        empty_snippet = "No Evidence excerpt" if language == "en" else "无证据片段"
        lines.append(f"- {source_id}: {snippet or empty_snippet}")
    return "\n".join(lines) or "- none"


def _build_node_prompt_mode_user_prompt(
    *,
    state: "ReportState",
    current_node: dict,
    retrieval_mode: str,
    section_contract: dict,
    evidence_cards: list[dict],
    section_brief: str,
    review_note: str,
    postwrite_note: str,
    previous_draft: str,
    previous_sections_text: str,
    budget_total: int,
    budget_used: int,
    budget_remaining: int,
    total_nodes: int,
    completed_nodes: int,
    remaining_nodes: int,
) -> str:
    allowed_evidence_ids = section_contract.get("allowed_evidence_ids") or state["node_evidence_map"].get(current_node["node_id"], [])
    question_lines = "\n".join(f"- {question}" for question in section_contract.get("must_answer_questions", [])) or "- none"
    evidence_lines = _format_node_evidence_snippets(evidence_cards, language=state_output_language(state))
    node_query_history = format_node_query_history(
        state,
        node_id=str(current_node["node_id"]),
        language=state_output_language(state),
    )
    research_current_date, research_current_year = _research_time_context(state)
    language = state_output_language(state)
    current_outline_text = (
        str(state.get("research_plan", ""))
        .split("## Dynamic Outline Status", 1)[0]
        .strip()
    )
    if language == "en":
        phase_label = "postwrite" if retrieval_mode == "targeted" else "prewrite"
        user_prompt = (
            f"Retrieval mode: {retrieval_mode}_batch\n\nOriginal user query:\n{state['user_query']}\n\nNormalized user query:\n{state['normalized_query']}\n\n"
            f"Current complete outline (context only; retrieve for the current node exclusively):\n{current_outline_text or '- none'}\n\n"
            f"Unified research time reference: {research_current_date} ({research_current_year}). Use it for current/latest/recent requirements.\n\n"
            f"Current node id: {current_node['node_id']}\nCurrent node title: {current_node['title']}\nCurrent node goal: {current_node['goal']}\n"
            f"Current node questions: {', '.join(current_node.get('open_questions', [])) or 'none'}\nBackground keywords: {', '.join(state['background_keywords']) or 'none'}\n"
            f"Current evidence gaps: {', '.join(state['evidence_gaps']) or 'none'}\nMust-answer questions:\n{question_lines}\n\n"
            f"Authorized evidence ids: {', '.join(allowed_evidence_ids) or 'none'}\nCurrent bound evidence excerpts:\n{evidence_lines}\n\n"
            f"Previously generated report prose:\n{previous_sections_text}\n\nComplete retrieval history for the current node (original problem/query and actual admitted Evidence increment):\n{node_query_history}\n\n"
            f"Whole-report {phase_label} Tavily query budget: total {budget_total}; used {budget_used}; remaining {budget_remaining}. One executed query consumes one unit; remaining is a query count, not a round count. Nodes: total {total_nodes}; completed {completed_nodes}; after the current node {remaining_nodes} remain. This budget is shared by the whole phase and is a maximum, not a target for the current node. Generate only the minimum sufficient queries for gaps that materially affect this node's core answer, considering later nodes. Search less or not at all when current Evidence already supports the principal answer. Do not allocate mechanically or perfect non-critical details.\n"
            "Earlier prose provides continuity only and never expands authorized evidence ids. Check history item by item: do not repeat covered problems or retry an intent by synonym, word order, year, or generic qualifier. Retry a no-increment intent only through a materially different source path, object, metric, or Evidence target. Keep each query focused; target one authoritative source for closely related fields when appropriate and split only for genuinely distinct paths or definitions. Retrieval language is independent of report language; choose the language best suited to the target source.\n"
            f"Use current node id {current_node['node_id']} in target_ids. problem describes the concrete gap; query is directly executable.\n"
        )
        if retrieval_mode == "targeted":
            user_prompt += (
                f"\nCurrent Section Brief:\n{section_brief or '- none'}\n\nPrewrite note:\n{review_note or '- none'}\n\nPostwrite note:\n{postwrite_note or '- none'}\n\nPrevious current-node draft:\n{previous_draft or '- none'}\n\n"
                "This is postwrite targeted retrieval. Address unsupported claims, missing Evidence, and unanswered core questions identified by postwrite; do not rescan the section.\n"
            )
        user_prompt += (
            f"\nThe queries array must not exceed the remaining Tavily budget {budget_remaining}. Code will not truncate, merge, select, or rewrite it. Return only valid JSON: "
            f'{{"queries":[{{"target_ids":["{current_node["node_id"]}"],"problem":"information this query should add","query":"query 1"}}]}}'
        )
        return user_prompt
    phase_label = "写后" if retrieval_mode == "targeted" else "写前"
    user_prompt = (
        f"检索模式：{retrieval_mode}_batch\n\n"
        f"原始用户问题：\n{state['user_query']}\n\n"
        f"规范化用户问题：\n{state['normalized_query']}\n\n"
        f"当前完整大纲（仅用于理解当前节点在整篇报告中的位置、后续节点和全局任务边界；本轮仍只允许为当前节点检索）：\n{current_outline_text or '- none'}\n\n"
        f"本次研究的统一时间基准：{research_current_date}（{research_current_year}年）。涉及当前、最新或最近时间范围时以此为准。\n\n"
        f"当前节点 id：{current_node['node_id']}\n"
        f"当前节点标题：{current_node['title']}\n"
        f"当前节点目标：{current_node['goal']}\n"
        f"当前节点问题：{', '.join(current_node.get('open_questions', [])) or 'none'}\n"
        f"背景关键词：{', '.join(state['background_keywords']) or 'none'}\n"
        f"当前证据缺口：{', '.join(state['evidence_gaps']) or 'none'}\n"
        f"必须回答的问题：\n{question_lines}\n\n"
        f"允许使用的 evidence ids：{', '.join(allowed_evidence_ids) or 'none'}\n"
        f"当前节点已绑定证据片段：\n{evidence_lines}\n\n"
        f"此前已经生成的报告正文：\n{previous_sections_text}\n\n"
        f"当前节点完整历史检索记录（按实际执行顺序；包含 Retriever 原样生成的 problem/query 以及每条 query 实际新增的准入证据）：\n{node_query_history}\n\n"
        f"整篇报告{phase_label} Tavily 查询总预算：{budget_total} 次；已使用：{budget_used} 次；剩余：{budget_remaining} 次。\n"
        "预算计数单位必须按 query 理解：你生成并实际执行 1 条 query，就消耗 1 次 Tavily 搜索额度。"
        f"当前剩余的 {budget_remaining} 次不是检索轮数，而是最多还能实际执行 {budget_remaining} 条 query。\n"
        f"报告执行节点总数：{total_nodes}；已完成节点：{completed_nodes}；当前节点之后仍待处理：{remaining_nodes} 个节点。\n"
        "剩余 Tavily 预算是整篇报告后续同一阶段共享的最大可用额度，不是当前节点应该尽量使用的额度。"
        "在决定本轮生成多少条 query 之前，必须先同时考虑当前节点是否属于用户核心要求、缺口是否会明显影响本节主要结论、剩余搜索额度以及后续尚待处理节点。"
        "只为会明显影响当前节点核心回答的缺口生成搜索，不追求把当前节点的所有背景、边缘细节或可选补充搜到完美。"
        "如果当前主要问题已经能由现有证据可靠回答，即使仍有可扩展细节，也应少搜或不搜，把额度留给后续节点。"
        "不要机械平均分配预算，也不要为了完善当前节点的非关键细节过度消耗后续节点可能需要的检索资源。\n"
        "此前正文只用于理解整篇报告已经写了什么、避免重复并保持后续分析一致；它不会扩大当前节点可引用的 evidence ids。\n"
        "只针对当前节点已绑定证据仍未覆盖的关键内容生成查询。"
        "生成新查询前必须逐条检查上面的当前节点完整历史检索记录：不要重复已经被新增证据覆盖的 problem，也不要只通过替换近义词、调整词序、增删年份或泛化限定词来重复已经执行过的同一检索意图。"
        "如果某个历史 query 未产生新增准入证据，只有在你能提出实质不同的来源路径、对象、指标或证据目标时才值得再次尝试；不要仅用同义改写继续搜索。连续无新增证据的停止由系统状态控制。"
        "每条 query 应保持清楚、可搜索，不要让单个查询承担过大的任务量；如果多个高度相关的信息通常可以由同一权威来源共同覆盖，应优先检索该来源，不要机械按字段拆分。"
        "只有不同信息确实依赖不同来源路径、不同口径或独立核验时，再拆成互补查询。\n"
        f"每个查询的 target_ids 使用当前节点 id {current_node['node_id']}；problem 说明具体证据缺口，query 保持为可直接执行的搜索字符串。\n"
    )
    if retrieval_mode == "targeted":
        user_prompt += (
            f"\n当前章节简报：\n{section_brief or '- none'}\n\n"
            f"写前评审说明：\n{review_note or '- none'}\n\n"
            f"写后说明：\n{postwrite_note or '- none'}\n\n"
            f"当前节点上一版草稿：\n{previous_draft or '- none'}\n\n"
            "这是写后定向补证据。优先处理 postwrite 指出的未支撑断言、缺失证据和仍未回答的核心问题，不要重新扫描整个章节。\n"
        )
    user_prompt += (
        f"\n你输出的 queries 数量不得超过当前剩余 Tavily 预算 {budget_remaining}。代码不会替你截断、合并、挑选或改写查询。"
        "只返回合法 JSON，不要 Markdown、说明或额外字段："
        f'{{"queries":[{{"target_ids":["{current_node["node_id"]}"],"problem":"本查询希望补充的信息","query":"query 1"}}]}}'
    )
    return user_prompt


def _run_retriever_prompt_mode(
    *,
    state: "ReportState",
    runtime: "GraphRuntime",
    system_prompt: str,
    retrieval_mode: str,
    current_node: dict,
    section_contract: dict,
    evidence_cards: list[dict],
    section_brief: str,
    review_note: str,
    postwrite_note: str,
    previous_draft: str,
    extra: dict[str, str],
    max_tavily_calls: int,
    max_pubmed_calls_per_step: int = _FALLBACK_MAX_PUBMED_CALLS_PER_STEP,
) -> dict[str, Any]:
    del max_pubmed_calls_per_step
    status = "ok"
    prompt_extra = dict(extra)
    previous_sections_text = _previous_written_sections_context(state, current_node["node_id"])
    budget_total, budget_used, budget_remaining = _node_phase_budget_status(
        runtime=runtime, state=state, retrieval_mode=retrieval_mode
    )
    budget_remaining = min(max(0, int(max_tavily_calls)), budget_remaining)
    total_nodes, completed_nodes, remaining_nodes = _node_writing_progress(
        state, current_node["node_id"]
    )
    user_prompt = _build_node_prompt_mode_user_prompt(
        state=state,
        current_node=current_node,
        retrieval_mode=retrieval_mode,
        section_contract=section_contract,
        evidence_cards=evidence_cards,
        section_brief=section_brief,
        review_note=review_note,
        postwrite_note=postwrite_note,
        previous_draft=previous_draft,
        previous_sections_text=previous_sections_text,
        budget_total=budget_total,
        budget_used=budget_used,
        budget_remaining=budget_remaining,
        total_nodes=total_nodes,
        completed_nodes=completed_nodes,
        remaining_nodes=remaining_nodes,
    )
    query_records: list[dict[str, Any]] = []
    query_batch_diagnostics: dict[str, Any] = {}
    try:
        query_intents, query_records, query_batch_diagnostics = _request_outline_query_batch(
            runtime=runtime,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            language=state_output_language(state),
        )
        queries = list(query_intents)
    except Exception as exc:
        if not runtime.config.offline_fallback:
            raise
        queries = []
        status = "degraded"
        prompt_extra["reason"] = f"node_query_schema_failure: {exc}"
        query_batch_diagnostics = {
            "schema_failure_seen": True,
            "generation_attempt_count": 0,
            "regeneration_count": 0,
            "repair_attempt_count": 0,
            "repair_succeeded": False,
            "recovered": False,
            "attempt_errors": [str(exc)],
        }

    fallback_hits, usage_delta, executed_queries, tool_calls, tool_errors, resource_blocked = _run_outline_tavily_batch(
        runtime=runtime,
        queries=queries,
        remaining_budget=budget_remaining,
        result_limit=int(runtime.config.tavily_results_per_query),
    )
    if resource_blocked:
        status = "degraded"
        prompt_extra["reason"] = tool_errors[0] if tool_errors else "node_query_batch_resource_blocked"

    query_record_by_query: dict[str, dict[str, Any]] = {}
    for record in query_records:
        query = str(record.get("query", ""))
        if query and query not in query_record_by_query:
            query_record_by_query[query] = dict(record)

    search_results: list[dict] = []
    for _, query, result in fallback_hits:
        record = query_record_by_query.get(query, {})
        search_results.append(
            _annotate_result(
                result,
                current_node=current_node,
                query=query,
                retrieval_mode=retrieval_mode,
                target_ids=list(record.get("target_ids", []) or []),
                problem=str(record.get("problem", "")),
            )
        )

    prompt_extra["tavily_budget_total"] = str(budget_total)
    prompt_extra["tavily_budget_used_before_batch"] = str(budget_used)
    prompt_extra["tavily_budget_remaining_before_batch"] = str(budget_remaining)
    prompt_extra["writing_nodes_total"] = str(total_nodes)
    prompt_extra["writing_nodes_completed"] = str(completed_nodes)
    prompt_extra["writing_nodes_remaining_after_current"] = str(remaining_nodes)
    if retrieval_mode == "targeted":
        prompt_extra["postwrite_note"] = "present" if postwrite_note else "none"
        prompt_extra["section_brief"] = "present" if section_brief else "none"

    return {
        "status": status,
        "extra": prompt_extra,
        "user_prompt": user_prompt,
        "queries": list(executed_queries) if executed_queries else list(queries),
        "query_records": query_records,
        "query_batch_diagnostics": query_batch_diagnostics,
        "resource_blocked": resource_blocked,
        "search_results": search_results,
        "coverage_gaps": [],
        "usage_delta": usage_delta,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "reused_source_ids": [],
    }


def _build_tool_mode_user_prompt(

    *,
    state: "ReportState",
    retrieval_mode: str,
    current_node: dict | None,
    section_contract: dict | None,
    evidence_cards: list[dict],
    section_brief: str,
    review_note: str,
    postwrite_note: str,
    previous_draft: str,
    global_seed_evidence_ids: list[str],
    step_tavily_budget: int,
    tavily_result_limit: int,
    medical_context: bool,
    outline_targets: list[dict[str, Any]] | None = None,
) -> str:
    node_query_history = (
        format_node_query_history(
            state,
            node_id=str(current_node["node_id"]),
            language=state_output_language(state),
        )
        if current_node is not None
        else "- none"
    )
    if medical_context:
        search_tool_rules = (
            "- 生物医学文献问题优先使用 pubmed_search；官方网页、机构材料、政策和一般 web 来源使用 tavily_search。\n"
            "- pubmed_search 使用简洁关键词或 Boolean query：同义词用 OR，概念间用 AND；不要发送散文句。\n"
        )
        pubmed_budget_line = (
            f"- 每个检索步骤最多 {_TOOL_MODE_MAX_PUBMED_CALLS_PER_STEP} 次 pubmed_search 调用，缓存命中除外。\n"
        )
    else:
        search_tool_rules = (
            "- 使用 tavily_search 检索与当前缺口直接相关的官方网页、机构材料、报告、数据和一般 web 来源。\n"
        )
        pubmed_budget_line = ""
    if retrieval_mode == "outline_global":
        raise ValueError("outline_global uses one bounded query batch and never enters tool-call mode.")

    if current_node is None:
        raise ValueError("Node-level tool mode requires current_node.")
    question_lines = ", ".join((section_contract or {}).get("must_answer_questions", [])) or "none"
    evidence_lines = _format_node_evidence_snippets(evidence_cards, language=state_output_language(state))
    prompt = (
        f"Mode: {retrieval_mode}\n"
        "任务：由模型生成高质量检索词，并搜索当前节点所需的证据候选。\n"
        "工具使用规则：\n"
        f"{search_tool_rules}"
        f"- 当前阶段还可使用 {step_tavily_budget} 次 tavily_search 调用；这是阶段共享剩余额度，缓存命中不计。\n"
        f"{pubmed_budget_line}"
        f"- tavily_search 默认 limit 为 {tavily_result_limit}。\n"
        f"- 每次工具调用必须保持 limit <= {_TOOL_MODE_MAX_LIMIT}。\n\n"
        "查询生成规则：\n"
        "- 每条 query 应保持清楚、可搜索，不要让单个查询承担过大的任务量。\n"
        "- 如果多个高度相关的信息通常可以由同一权威来源共同覆盖，应优先检索该来源，不要机械按字段拆分；只有不同信息确实依赖不同来源路径、不同口径或独立核验时，再拆成互补查询。\n"
        "- 使用简短、高区分度的实体名、指标名、同义词和必要来源限定词，不要写散文句。\n"
        "- 多条查询必须提供不同的信息增量，不要机械改写或交换词序。\n"
        "- 只检索当前节点已绑定证据仍未覆盖的内容。\n"
        "- 逐条检查当前节点历史检索记录，不要通过近义词、词序、年份或泛化限定词改写后重复同一检索意图；历史中无新增证据的方向只有在存在实质不同的来源路径、对象、指标或证据目标时才值得再次尝试。\n\n"
        f"规范化用户问题：\n{state['normalized_query']}\n\n"
        f"当前节点 id：{current_node['node_id']}\n"
        f"当前节点标题：{current_node['title']}\n"
        f"当前节点目标：{current_node['goal']}\n"
        f"当前节点问题：{', '.join(current_node.get('open_questions', [])) or 'none'}\n"
        f"必须回答的问题：{question_lines}\n"
        f"背景关键词：{', '.join(state['background_keywords']) or 'none'}\n"
        f"当前证据缺口：{', '.join(state['evidence_gaps']) or 'none'}\n"
        f"当前节点证据卡片：\n{evidence_lines}\n\n"
        "完成工具调用后只返回：{\"done\":true}。\n\n"
        f"当前节点完整历史检索记录：\n{node_query_history}\n\n"
    )
    if retrieval_mode == "targeted":
        prompt += (
            f"当前章节简报：\n{section_brief or '- none'}\n\n"
            f"写前评审说明：\n{review_note or '- none'}\n\n"
            f"写后说明：\n{postwrite_note or '- none'}\n\n"
            f"当前节点上一版草稿：\n{previous_draft or '- none'}\n\n"
        )
    return prompt



def run_retriever(state: "ReportState", runtime: "GraphRuntime") -> dict:
    started_at = datetime.now(timezone.utc)
    retrieval_mode = _sanitize_retrieval_mode(state.get("current_retrieval_mode"))
    system_prompt = load_prompt("retriever.txt", language=state_output_language(state))
    status = "ok"
    node_label = "GLOBAL" if retrieval_mode == "outline_global" else (state.get("current_node_id") or "None")
    tool_mode_enabled = _tool_mode_available(runtime)
    _verbose_print(
        runtime,
        f"[RETRIEVER] mode={retrieval_mode} node={node_label} tool_mode={tool_mode_enabled}",
    )
    global_seed_evidence_ids = unique_preserve_order(
        [str(source_id).strip() for source_id in state.get("global_seed_evidence_ids", []) if str(source_id).strip()]
    )
    outline_target_attempt_counts = {
        str(section_id): max(0, int(count or 0))
        for section_id, count in (state.get("outline_target_attempt_counts", {}) or {}).items()
        if str(section_id).strip()
    }
    outline_target_evidence_map = {
        str(section_id): unique_preserve_order(
            [str(source_id).strip() for source_id in source_ids if str(source_id).strip()]
        )
        for section_id, source_ids in (state.get("outline_target_evidence_map", {}) or {}).items()
        if str(section_id).strip()
    }
    node_baseline_retrieval_counts = {
        str(node_id): max(0, int(count))
        for node_id, count in (state.get("node_baseline_retrieval_counts", {}) or {}).items()
        if str(node_id).strip()
    }
    node_no_admission_counts = {
        str(node_id): max(0, int(count))
        for node_id, count in (state.get("node_no_admission_counts", {}) or {}).items()
        if str(node_id).strip()
    }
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
    node_retrieval_memory = {
        str(node_id): _coerce_node_retrieval_memory_entry(entry)
        for node_id, entry in (state.get("node_retrieval_memory", {}) or {}).items()
        if str(node_id).strip()
    }
    step_jina_calls = 0
    step_pubmed_calls = 0
    coverage_gaps: list[str] = []
    memory_skipped_hydration_count = 0
    current_node_baseline_attempts = 0
    current_node_no_admission_rounds = 0
    current_node_final_admit_false_url_count = 0
    current_node_hydrated_failed_url_count = 0
    outline_last_new_evidence_ids = list(state.get("outline_last_new_evidence_ids", []))
    retrieval_diagnostic: dict[str, Any] = {
        "retrieval_mode": retrieval_mode,
        "node_id": node_label,
        "admission_policy": "shared_url_screen_fulltext_evidence",
        "candidate_processing_concurrency": max(
            1, int(runtime.config.candidate_processing_concurrency)
        ),
        "path": "unknown",
        "tool_calls": [],
        "tool_errors": [],
        "candidate_count": 0,
        "selected_candidate_ids": [],
        "candidate_records": [],
        "admission_reviews": [],
        "hydrated_candidates": [],
        "final_admission": [],
        "needs_reader": [],
        "final_json_error": "",
        "admission_action_taken": "",
        "repair_attempted": False,
        "repair_succeeded": False,
        "admission_format_error": "",
        "fallback_admission_failed": False,
        "final_admission_format_error": "",
        "search_results_count": 0,
        "search_result_candidate_count": 0,
        "selected_url_count": 0,
        "selected_valid_id_count": 0,
        "pdf_skipped_count": 0,
        "extraction_started_count": 0,
        "extraction_succeeded_count": 0,
        "extract_failed_count": 0,
        "page_read_count": 0,
        "reader_completed_count": 0,
        "evidence_admitted_count": 0,
        "query_count": 0,
        "raw_url_count": 0,
        "unique_candidate_count": 0,
        "reader_success_count": 0,
        "admitted_source_count": 0,
        "evidence_excerpt_count": 0,
        "source_yield": 0.0,
        "selecturl_precision": 0.0,
        "reader_precision": 0.0,
        "evidence_density": 0.0,
        "query_history_records": [],
        "query_schema_failure": False,
        "outline_query_generation_attempt_count": 0,
        "outline_query_regeneration_count": 0,
        "outline_query_repair_attempt_count": 0,
        "outline_query_repair_succeeded": False,
        "outline_query_recovered": False,
        "outline_query_attempt_errors": [],
        "selecturl_schema_failure": False,
        "phase_status": "ok",
        "selection_outcome": "model_selection",
        "reader_distillations": [],
        "distillation_count": 0,
        "distillation_admit_recommendation_count": 0,
        "distillation_reject_count": 0,
        "distillation_invalid_count": 0,
        "hydrated_success_count": 0,
        "hydrated_skipped_count": 0,
        "hydrated_failed_count": 0,
        "duplicate_query_skip_count": 0,
        "duplicate_candidate_url_count": 0,
        "outline_target_ids": [],
        "outline_target_query_counts": {},
        "covered_outline_target_ids": [],
        "uncovered_outline_target_ids": [],
        "outline_coverage_ratio": 0.0,
        "reasons": [],
    }
    candidate_records: list[dict[str, Any]] = []
    admission_reviews: list[dict[str, str]] = []
    hydrated_candidate_records: list[dict[str, Any]] = []
    reader_distillation_records: list[dict[str, Any]] = []
    final_admission_records: list[dict[str, Any]] = []
    page_read_records: list[dict[str, Any]] = []

    if retrieval_mode == "outline_global":
        outline_goals = _outline_global_goals(state)
        # Outline retrieval receives the complete current outline. The model chooses
        # one or more high-value gaps instead of following a fixed chapter-by-chapter order.
        outline_targets = _select_outline_retrieval_targets(state)
        outline_target_query_counts = {
            str(target["section_id"]): 0
            for target in outline_targets
        }
        retrieval_diagnostic["outline_target_ids"] = [
            str(target["section_id"])
            for target in outline_targets
        ]
        extra: dict[str, str] | None = {"node_id": "GLOBAL", "mode": retrieval_mode}
        extra["outline_targets"] = ", ".join(retrieval_diagnostic["outline_target_ids"]) or "none"
        # Outline retrieval is deliberately one bounded research batch.
        # The model plans a complementary query array once; code then executes
        # that batch and returns the resulting evidence to Planner.

        retrieval_diagnostic["path"] = "outline_batch"
        _verbose_print(runtime, "[RETRIEVER-BATCH] planning one complementary outline query batch")
        current_outline_text = (
            str(state.get("research_plan", ""))
            .split("## Dynamic Outline Status", 1)[0]
            .strip()
        )
        language = state_output_language(state)
        unnamed_node = "Untitled node" if language == "en" else "未命名节点"
        unnamed_source = "Untitled source" if language == "en" else "未命名来源"
        no_summary = "No summary" if language == "en" else "无摘要"
        node_index_lines = "\n".join(
            f"- {str(node.get('node_id', '')).strip()}: {str(node.get('title', '')).strip() or unnamed_node}"
            for node in state.get("outline_nodes", [])
            if bool(node.get("is_leaf", True)) and str(node.get("node_id", "")).strip()
        ) or "- none"
        query_history_text = _format_outline_query_history(state)
        evidence_index_lines = "\n".join(
            f"- {_display_outline_evidence_id(str(entry.get('source_id', '')).strip())} | "
            f"{str(entry.get('title', '')).strip() or unnamed_source} | "
            f"{truncate(str(entry.get('snippet', '')).strip(), 280) or no_summary}"
            for entry in state.get("evidence_registry", [])
            if str(entry.get("source_id", "")).strip()
        ) or "- none"
        raw_review = str(state.get("outline_review_raw", "")).strip()
        research_current_date, research_current_year = _research_time_context(state)
        top_level_target_ids = [
            str(target.get("section_id", "")).strip()
            for target in outline_targets
            if str(target.get("section_id", "")).strip()
        ]
        remaining_budget = max(0, _jina_step_budget(
            runtime=runtime, state=state, retrieval_mode=retrieval_mode, node_id=node_label
        ) - step_jina_calls)
        retrieval_diagnostic["outline_tavily_remaining_before_batch"] = remaining_budget
        extra["outline_tavily_remaining_before_batch"] = str(remaining_budget)
        if state_output_language(state) == "en":
            user_prompt = (
                "Retrieval mode: outline_batch\n\n"
                f"Complete user query:\n{state['user_query']}\n\nCurrent complete outline (verbatim Planner output with Evidence IDs on leaves):\n{current_outline_text or '- none'}\n\n"
                f"System leaf-node index (only for interpreting Analyst N identifiers):\n{node_index_lines}\n\nCompact existing Evidence index:\n{evidence_index_lines}\n\n"
                f"Historical retrieval paths and actual new Evidence:\n{query_history_text}\n\nRaw Analyst feedback:\n{raw_review or '- none'}\n\n"
                f"Current top-level section IDs: {', '.join(top_level_target_ids) or 'none'}. Unified research time reference: {research_current_date} ({research_current_year}).\n"
                f"Remaining Tavily query budget for this batch: {remaining_budget}. The queries array must not exceed it. Select the highest-value minimum sufficient set yourself; code will not truncate or choose. Remaining budget is a maximum, not a target.\n"
                "Identify blocking Evidence gaps from the complete outline, then generate only necessary complementary queries. Prioritize unresolved dependencies affecting later objects, scope, or comparison when useful, but do not search indefinitely for perfect certainty. For finite ranked or classified comparison sets, use the operational set instantiated in the latest outline; verify it further only when new Evidence may materially change members, count, or definition. Do not invent lists for open topics. Target one authoritative source when it can cover closely related fields; split only for distinct source paths, definitions, or independent verification. Keep queries focused and do not pad the batch.\n"
                "Every query object must contain target_ids, problem, and query. target_ids names the top-level section(s) served; problem states the concrete gap. Judge duplication by entity, metric/rating, evidence objective, and source path—not string alone. Do not repeat an intent by changing year, word order, abbreviation, or official/latest. After no increment, retry only through a materially different path such as an official page, annual report, regulatory filing, agency entity page, or methodology. Undisclosed, not found, not applicable, entity-mismatched, or incomparable requires actual retrieval history and cannot be assigned to an unsearched core object. Do not build a complete matrix, but obtain reasonable baseline coverage for every explicit fixed core object.\n"
                "For current/latest/recent requirements, verify the latest release and distinguish release year, underlying data period, and effective date. Older latest-available data may be used with its lag after reasonable update checking. Retrieval language is independent of report language; choose each query language for its target source.\n"
                'Return only valid JSON: {"queries":[{"target_ids":["S3"],"problem":"...","query":"..."}]}. Do not call tools or explain.'
            )
        else:
            user_prompt = (
            "检索模式：outline_batch\n\n"
            f"用户完整问题：\n{state['user_query']}\n\n"
            f"当前完整大纲（Planner 原样输出，叶子节点直接标注 Evidence IDs）：\n{current_outline_text or '- none'}\n\n"
            f"系统分配的叶子节点编号索引（仅用于理解 Analyst 对 N 编号的引用）：\n{node_index_lines}\n\n"
            f"已有证据精简索引：\n{evidence_index_lines}\n\n"
            f"历史检索路径及实际新增证据：\n{query_history_text}\n\n"
            f"Analyst 原始意见：\n{raw_review or '- none'}\n\n"
            f"当前一级章节 IDs：{', '.join(top_level_target_ids) or 'none'}。\n"
            f"本次研究的统一时间基准：{research_current_date}（{research_current_year}年）。\n"
            f"本轮当前实际剩余 Tavily 查询预算：{remaining_budget} 次。你输出的 queries 数量不得超过这个剩余预算；请由你自己在预算内选择最值得执行的查询，代码不会替你截断或挑选。剩余预算只是可用上限，不是本轮需要尽量消耗的目标；应生成解决当前 blocking gaps 所需的最小充分查询集合，能用更少查询可靠推进核心回答时不要额外扩展查询。\n"
            "请先从完整大纲判断本轮阻塞性证据缺口，再根据真实缺口数量和任务复杂度生成必要数量的互补查询；"
            "如果某个尚未解决的问题会显著影响后续研究对象、范围或比较口径，可以优先考虑补充该问题，但不要求必须完全解决后才能研究其他内容。若继续确认该前置问题的预期信息增益已经较低，应保留当前不确定性并继续整体研究，而不是为了锁定前置条件反复搜索。由你根据任务语义判断依赖关系，不按章节编号机械排序。"
            "对于依赖明确排名、名单、标准或分类结果的比较型任务，可以把有限、可枚举的基础对象集合视为较高优先级研究对象；但不要把绝对唯一、完全无争议的名单当成展开其他检索的硬门槛。一旦 Planner 已在当前大纲中明确列出操作性对象集合，后续对象级专项检索应以当前大纲中的该集合为准；只有新证据较可能实质改变集合成员、数量或主要口径，或任务本身要求比较不同名单时，才继续把对象集合验证作为主要目标。开放主题不要人为制造对象清单。"
            "不要为了凑数量增加重复或低价值查询。"
            "对同一对象，如果多个高度相关的核心字段通常可由同一个权威来源共同覆盖，应优先以该权威来源为检索目标，让一条清晰且范围适中的 query 共同服务这些相关字段，不要机械按对象×指标拆成查询矩阵；例如公司年报或官方财务结果页可能同时覆盖资产、收入或保费、增长基础、资本和分红等相关信息。只有不同字段确实依赖不同来源路径、不同口径或需要独立核验时，才拆成互补查询；同时不要把过多实体、彼此独立的问题或过宽时间范围强塞进一条 query。"
            "每个查询对象必须同时给出 target_ids、problem 和 query。target_ids 由你根据当前完整大纲判断，"
            "填写该查询试图解决的一个或多个一级章节 ID；problem 说明该查询试图解决的具体问题或缺口。"
            "不要重复输出完全相同的 query；如果同一条搜索同时服务多个一级章节，把这些章节 ID 一并写入同一个 target_ids。"
            "后续轮次只能聚焦当前阻塞性缺口，不得为了丰富内容扩大范围。"
            "判断重复不仅看字符串，还要看目标实体、核心指标或评级类型、证据缺口和来源路径。"
            "同一实体、同一指标和同一来源方向已经检索过时，仅改变年份、词序、机构全称或缩写、issuer 等近义表达、official/latest 等无实质限定词，不构成信息增量。"
            "同一路径已搜索但没有新增证据时，必须改变真实来源路径，例如官方评级页、年报、监管文件、评级机构实体页或方法论文件；否则停止搜索该字段。"
            "未公开、未发现、不适用、评级主体不同、评级类型不同或无法直接比较可以成为有效结论，但应有实际检索历史作为依据；尚未针对性检索的用户核心对象或核心维度不能直接按未公开/不可得处理。不要无限搜索，也不需要为每个对象补齐所有来源、所有类型和所有时间字段，但用户明确指定的固定核心对象应先获得合理的基础检索覆盖。"
            "用户要求最新、当前、最近一期或目前状态时，不要在尚未核验前预设某个历史年份就是最新。优先使用 latest/current、官方当前入口、不限定年份的版本页或当前年份查询，必要时先确认最新发布版本；对年度榜单、报告、统计、评级、法规和数据库版本，要区分发布/版次年份、底层数据年度或统计期和生效日期。"
            "只有用户明确要求历史变化、历史对比或某一历史年份时才固定历史年份；当前评级、政策和公司信息优先官方当前页面、最新评级行动、最新年报和当前监管页面。如果较旧数据经合理检索后确认仍是最新可得，应保留其资料时滞，而不是把数据年份当作当前年份。"
            "只返回合法 JSON：{\"queries\":[{\"target_ids\":[\"S3\"],\"problem\":\"...\",\"query\":\"...\"}]}。"
            "不要调用工具，不要解释。"
            )
        query_records: list[dict[str, Any]] = []
        query_batch_diagnostics: dict[str, Any] = {}
        try:
            query_intents, query_records, query_batch_diagnostics = _request_outline_query_batch(
                runtime=runtime,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                language=state_output_language(state),
            )
            retrieval_diagnostic["query_schema_failure"] = bool(
                query_batch_diagnostics.get("schema_failure_seen", False)
            )
            retrieval_diagnostic["outline_query_generation_attempt_count"] = int(
                query_batch_diagnostics.get("generation_attempt_count", 0) or 0
            )
            retrieval_diagnostic["outline_query_regeneration_count"] = int(
                query_batch_diagnostics.get("regeneration_count", 0) or 0
            )
            retrieval_diagnostic["outline_query_repair_attempt_count"] = int(
                query_batch_diagnostics.get("repair_attempt_count", 0) or 0
            )
            retrieval_diagnostic["outline_query_repair_succeeded"] = bool(
                query_batch_diagnostics.get("repair_succeeded", False)
            )
            retrieval_diagnostic["outline_query_recovered"] = bool(
                query_batch_diagnostics.get("recovered", False)
            )
            retrieval_diagnostic["outline_query_attempt_errors"] = list(
                query_batch_diagnostics.get("attempt_errors", []) or []
            )
            if retrieval_diagnostic["outline_query_recovered"]:
                retrieval_diagnostic["reasons"].append("outline_query_schema_recovered")
        except Exception as exc:
            if not runtime.config.offline_fallback:
                raise
            query_intents = []
            status = "degraded"
            extra["reason"] = f"outline_query_schema_failure: {exc}"
            retrieval_diagnostic["query_schema_failure"] = True
            retrieval_diagnostic["phase_status"] = "degraded"
            retrieval_diagnostic["reasons"].append("outline_query_schema_failure")
        queries = _outline_global_queries(
            state=state,
            query_intents=query_intents,
            outline_goals=outline_goals,
            outline_targets=outline_targets,
        )
        all_candidates: dict[str, dict[str, Any]] = {}
        fallback_hits, usage_delta, executed_queries, fallback_tool_calls, fallback_tool_errors, resource_blocked = _run_outline_tavily_batch(
            runtime=runtime,
            queries=queries,
            remaining_budget=remaining_budget,
            result_limit=int(runtime.config.tavily_results_per_query),
        )
        if resource_blocked:
            status = "degraded"
            retrieval_diagnostic["resource_blocked"] = True
            retrieval_diagnostic["phase_status"] = "degraded"
            retrieval_diagnostic["reasons"].append("outline_query_batch_resource_blocked")
        step_jina_calls += max(0, int(usage_delta.get("tavily_call_count", usage_delta.get("jina_call_count", 0))))
        retrieval_diagnostic["tool_calls"].extend(fallback_tool_calls)
        retrieval_diagnostic["tool_errors"].extend(fallback_tool_errors)
        retrieval_diagnostic["query_count"] = len(executed_queries)
        retrieval_diagnostic["raw_url_count"] = len(fallback_hits)
        queries = list(executed_queries) if executed_queries else list(queries)
        query_target_ids: dict[str, list[str]] = {}
        query_problems: dict[str, str] = {}
        for record in query_records:
            query = str(record.get("query", ""))
            if not query:
                continue
            query_target_ids[query] = list(record.get("target_ids", []) or [])
            query_problems[query] = str(record.get("problem", ""))
        for query in executed_queries:
            for target_id in query_target_ids.get(query, []):
                normalized_target_id = str(target_id).strip()
                if normalized_target_id:
                    outline_target_query_counts[normalized_target_id] = (
                        outline_target_query_counts.get(normalized_target_id, 0) + 1
                    )
        retrieval_diagnostic["outline_target_query_counts"] = dict(outline_target_query_counts)
        for index, (_, query, result) in enumerate(fallback_hits, start=1):
            candidate_id = f"F{index}"
            all_candidates[candidate_id] = _annotate_outline_result(
                result,
                query=query,
                retrieval_mode=retrieval_mode,
                target_ids=query_target_ids.get(query),
                problem=query_problems.get(query, ""),
            )
        all_candidates, duplicate_candidate_url_count = _deduplicate_candidates_by_read_intent(all_candidates)
        retrieval_diagnostic["duplicate_candidate_url_count"] = duplicate_candidate_url_count
        retrieval_diagnostic["unique_candidate_count"] = len(all_candidates)
        global_memory_entry = _coerce_node_retrieval_memory_entry(
            node_retrieval_memory.get("GLOBAL", {})
        )
        previously_read_intents: set[str] = set()
        for entry in state.get("evidence_registry", []):
            if not isinstance(entry, dict):
                continue
            entry_url = str(entry.get("url", ""))
            entry_metadata = dict(entry.get("raw_metadata", {}) or {})
            entry_intents = _retrieval_intents_from_metadata(entry_metadata)
            if entry_intents:
                for intent in entry_intents:
                    key = _read_intent_key_from_parts(
                        url=entry_url,
                        target_ids=list(intent.get("target_ids", []) or []),
                        problem=str(intent.get("problem", "")),
                        query=str(intent.get("query", "")),
                    )
                    if key:
                        previously_read_intents.add(key)
        for memory_key in (
            "hydrated_failed_intents",
            "final_admit_false_intents",
            "admitted_intents",
        ):
            previously_read_intents.update(
                str(item).strip()
                for item in global_memory_entry.get(memory_key, [])
                if str(item).strip()
            )
        before_existing_filter_count = len(all_candidates)
        all_candidates = {
            candidate_id: candidate
            for candidate_id, candidate in all_candidates.items()
            if _candidate_read_intent_key(candidate) not in previously_read_intents
        }
        retrieval_diagnostic["previously_visited_candidate_url_count"] = (
            before_existing_filter_count - len(all_candidates)
        )
        retrieval_diagnostic["previously_processed_read_intent_count"] = (
            before_existing_filter_count - len(all_candidates)
        )
        all_candidates = _reindex_candidates(all_candidates)
        selector_scope_context = unique_preserve_order(
            [
                f"用户问题：{state['normalized_query']}",
                f"叶子节点索引：{' | '.join(line[2:] if line.startswith('- ') else line for line in node_index_lines.splitlines())}",
                f"Analyst 原始意见：{truncate(raw_review, 1200) if raw_review else 'none'}",
            ]
        )
        admission_payload = _run_admission_review(
            runtime=runtime,
            candidates=all_candidates,
            node_label="GLOBAL",
            retrieval_mode=retrieval_mode,
            must_answer_questions=[],
            scope_context=selector_scope_context,
            path="outline_batch",
            conservative_on_failure=True,
            language=state_output_language(state),
        )
        admission_diagnostics = dict(admission_payload.get("diagnostics", {}) or {})
        admission_diagnostics["selected_url_limit"] = 0
        admission_payload["diagnostics"] = admission_diagnostics
        candidate_records = list(admission_payload.get("candidate_records", []))
        admission_reviews = list(admission_payload.get("admission_reviews", []))
        coverage_gaps = list(admission_payload.get("coverage_gaps", []))
        hydration_payload = _run_hydration_and_final_admission(
            runtime=runtime,
            candidates=all_candidates,
            admission_reviews=admission_reviews,
            admitted_candidate_ids=list(admission_payload.get("admitted_candidate_ids", [])),
            node_label="GLOBAL",
            retrieval_mode=retrieval_mode,
            must_answer_questions=[],
            path="outline_batch",
            current_node=None,
            section_contract=None,
            node_memory_entry=global_memory_entry,
            # outline_iteration_count stores completed cycles.  Pages retrieved
            # here belong to the next in-progress outline research round.
            outline_round=max(0, int(state.get("outline_iteration_count", 0) or 0)) + 1,
            language=state_output_language(state),
        )
        node_retrieval_memory["GLOBAL"] = _coerce_node_retrieval_memory_entry(
            hydration_payload.get("node_memory_entry", global_memory_entry)
        )
        hydrated_candidate_records = list(hydration_payload.get("hydrated_candidates", []))
        reader_distillation_records = list(hydration_payload.get("reader_distillations", []))
        final_admission_records = list(hydration_payload.get("final_admission", []))
        page_read_records = list(hydration_payload.get("page_read_records", []))
        coverage_gaps = unique_preserve_order(coverage_gaps + list(hydration_payload.get("coverage_gaps", [])))
        final_admitted_candidate_ids = list(hydration_payload.get("final_admitted_candidate_ids", []))
        selected_for_visit_count = len(
            [review for review in admission_reviews if str(review.get("action", "")).lower() == "hydrate"]
        )
        _verbose_print(
            runtime,
            f"[RETRIEVER-SELECTURL] candidates={len(all_candidates)} selected={selected_for_visit_count} "
            f"selector_groups={int(admission_diagnostics.get('admission_batch_count', 0) or 0)} "
            f"selector_concurrency={min(5, max(1, int(runtime.config.candidate_processing_concurrency)))} "
            f"visit_concurrency={min(5, max(1, int(runtime.config.candidate_processing_concurrency)))} "
            "selected_limit=none",
        )
        search_results = [
            all_candidates[candidate_id]
            for candidate_id in final_admitted_candidate_ids
            if candidate_id in all_candidates
        ]
        retrieval_diagnostic["candidate_count"] = len(candidate_records)
        retrieval_diagnostic["url_selector_mode"] = "per_query_select_url"
        retrieval_diagnostic["url_selector_selected_count"] = selected_for_visit_count
        retrieval_diagnostic["url_selector_advanced_count"] = int(
            admission_diagnostics.get("advanced_selected_count", 0) or 0
        )
        retrieval_diagnostic["url_selector_limit"] = 0
        retrieval_diagnostic["search_result_candidate_count"] = len(candidate_records)
        retrieval_diagnostic["selected_url_count"] = selected_for_visit_count
        retrieval_diagnostic["selected_valid_id_count"] = selected_for_visit_count
        retrieval_diagnostic["pdf_skipped_count"] = int(hydration_payload.get("pdf_skipped_count", 0) or 0)
        retrieval_diagnostic["extraction_started_count"] = int(hydration_payload.get("extraction_started_count", 0) or 0)
        retrieval_diagnostic["extraction_succeeded_count"] = int(hydration_payload.get("extraction_succeeded_count", 0) or 0)
        retrieval_diagnostic["extract_failed_count"] = int(hydration_payload.get("extract_failed_count", 0) or 0)
        retrieval_diagnostic["page_read_count"] = int(hydration_payload.get("page_read_count", 0) or 0)
        retrieval_diagnostic["reader_completed_count"] = int(hydration_payload.get("reader_completed_count", 0) or 0)
        retrieval_diagnostic["search_results_per_query"] = _OUTLINE_SEARCH_RESULTS_PER_QUERY
        retrieval_diagnostic["selected_candidate_ids"] = list(final_admitted_candidate_ids)
        retrieval_diagnostic["candidate_records"] = list(candidate_records)
        retrieval_diagnostic["admission_reviews"] = list(admission_reviews)
        retrieval_diagnostic["hydrated_candidates"] = list(hydrated_candidate_records)
        retrieval_diagnostic["final_admission"] = list(final_admission_records)
        retrieval_diagnostic["needs_reader"] = list(hydration_payload.get("needs_reader", []))
        retrieval_diagnostic["reader_distillations"] = list(reader_distillation_records)
        retrieval_diagnostic["final_admission_format_error"] = str(
            hydration_payload.get("final_admission_format_error", "") or ""
        )
        retrieval_diagnostic["candidate_processing_concurrency"] = int(
            hydration_payload.get(
                "candidate_processing_concurrency",
                runtime.config.candidate_processing_concurrency,
            )
            or runtime.config.candidate_processing_concurrency
        )
        retrieval_diagnostic["distillation_count"] = int(hydration_payload.get("distillation_count", 0) or 0)
        retrieval_diagnostic["distillation_admit_recommendation_count"] = int(
            hydration_payload.get("distillation_admit_recommendation_count", 0) or 0
        )
        retrieval_diagnostic["distillation_reject_count"] = int(
            hydration_payload.get("distillation_reject_count", 0) or 0
        )
        retrieval_diagnostic["distillation_invalid_count"] = int(
            hydration_payload.get("distillation_invalid_count", 0) or 0
        )
        retrieval_diagnostic["hydrated_success_count"] = int(
            hydration_payload.get("hydrated_success_count", 0) or 0
        )
        retrieval_diagnostic["hydrated_skipped_count"] = int(
            hydration_payload.get("hydrated_skipped_count", 0) or 0
        )
        retrieval_diagnostic["hydrated_failed_count"] = int(
            hydration_payload.get("hydrated_failed_count", 0) or 0
        )
        retrieval_diagnostic["final_json_error"] = str(admission_payload.get("final_json_error", "") or "")
        admission_diag = dict(admission_payload.get("diagnostics", {}) or {})
        retrieval_diagnostic["admission_action_taken"] = str(admission_diag.get("admission_action_taken", "") or "")
        retrieval_diagnostic["repair_attempted"] = bool(admission_diag.get("repair_attempted", False))
        retrieval_diagnostic["repair_succeeded"] = bool(admission_diag.get("repair_succeeded", False))
        retrieval_diagnostic["admission_format_error"] = str(admission_diag.get("admission_format_error", "") or "")
        retrieval_diagnostic["fallback_admission_failed"] = bool(admission_diag.get("fallback_admission_failed", False))
        retrieval_diagnostic["admission_batch_count"] = int(admission_diag.get("admission_batch_count", 1) or 1)
        retrieval_diagnostic["admission_batch_size"] = int(
            admission_diag.get("admission_batch_size", runtime.config.admission_batch_candidate_limit)
            or runtime.config.admission_batch_candidate_limit
        )
        retrieval_diagnostic["admission_batch_failed_count"] = int(
            admission_diag.get("admission_batch_failed_count", 0) or 0
        )
        retrieval_diagnostic["selecturl_schema_failure"] = bool(admission_diag.get("selecturl_schema_failure", False))
        retrieval_diagnostic["phase_status"] = str(admission_diag.get("phase_status", retrieval_diagnostic.get("phase_status", "ok")))
        retrieval_diagnostic["selection_outcome"] = str(admission_diag.get("selection_outcome", "model_selection"))
        if retrieval_diagnostic["selecturl_schema_failure"]:
            status = "degraded"
            retrieval_diagnostic["reasons"].append("selecturl_schema_failure")
            extra["selecturl_schema_failure"] = "true"
        if coverage_gaps:
            extra["coverage_gaps"] = "; ".join(coverage_gaps[:4])
        if retrieval_diagnostic["needs_reader"]:
            extra["needs_reader"] = str(len(retrieval_diagnostic["needs_reader"]))
        registry = EvidenceRegistry(state["evidence_registry"])
        registered_entries = registry.register_results(search_results)
        admitted_evidence_by_candidate: dict[str, list[str]] = {}
        returned_evidence_by_query: dict[str, list[dict[str, str]]] = {}
        for result, entry in zip(search_results, registered_entries):
            metadata = dict(result.get("raw_metadata", {}) or {})
            candidate_id = str(metadata.get("candidate_id", ""))
            if candidate_id:
                admitted_evidence_by_candidate.setdefault(candidate_id, []).append(entry.source_id)
            intent_queries = unique_preserve_order(
                str(intent.get("query", "")).strip()
                for intent in _retrieval_intents_from_metadata(metadata)
                if str(intent.get("query", "")).strip()
            )
            if not intent_queries:
                fallback_query = str(metadata.get("retrieval_query", "")).strip()
                intent_queries = [fallback_query] if fallback_query else []
            for query in intent_queries:
                returned_evidence_by_query.setdefault(query, []).append({
                    "source_id": entry.source_id,
                    "summary": truncate(str(entry.snippet), 320),
                })
        for record in page_read_records:
            record["admitted_evidence_ids"] = admitted_evidence_by_candidate.get(str(record.get("candidate_id", "")), [])
        _persist_page_read_records(runtime, page_read_records)
        registered_source_ids = unique_preserve_order(
            [entry.source_id for entry in registered_entries]
        )
        retrieval_diagnostic["evidence_admitted_count"] = len(registered_source_ids)
        retrieval_diagnostic["admitted_source_count"] = len(registered_source_ids)
        retrieval_diagnostic["reader_success_count"] = max(
            0,
            int(retrieval_diagnostic.get("distillation_count", 0) or 0)
            - int(retrieval_diagnostic.get("distillation_invalid_count", 0) or 0),
        )
        retrieval_diagnostic["evidence_excerpt_count"] = sum(
            len([
                excerpt
                for excerpt in (dict(result.get("raw_metadata", {}) or {}).get("evidence", []) or [])
                if str(excerpt).strip()
            ])
            for result in search_results
        )
        query_count = int(retrieval_diagnostic.get("query_count", 0) or 0)
        selected_url_count = int(retrieval_diagnostic.get("selected_url_count", 0) or 0)
        reader_success_count = int(retrieval_diagnostic.get("reader_success_count", 0) or 0)
        admitted_source_count = int(retrieval_diagnostic.get("admitted_source_count", 0) or 0)
        evidence_excerpt_count = int(retrieval_diagnostic.get("evidence_excerpt_count", 0) or 0)
        retrieval_diagnostic["source_yield"] = (
            admitted_source_count / query_count if query_count else 0.0
        )
        retrieval_diagnostic["selecturl_precision"] = (
            admitted_source_count / selected_url_count if selected_url_count else 0.0
        )
        retrieval_diagnostic["reader_precision"] = (
            admitted_source_count / reader_success_count if reader_success_count else 0.0
        )
        retrieval_diagnostic["evidence_density"] = (
            evidence_excerpt_count / admitted_source_count if admitted_source_count else 0.0
        )
        retrieval_diagnostic["query_history_records"] = [
            {
                "target_ids": list(item.get("target_ids", []) or []),
                "problem": str(item.get("problem", "")),
                "query": str(item.get("query", "")),
                "returned_evidence": list(returned_evidence_by_query.get(str(item.get("query", "")), [])),
            }
            for item in query_records
        ]
        outline_last_new_evidence_ids = unique_preserve_order(
            [entry.source_id for entry in registered_entries]
        )
        for section_id, count in outline_target_query_counts.items():
            if count > 0:
                outline_target_attempt_counts[section_id] = outline_target_attempt_counts.get(section_id, 0) + 1
        node_evidence_map = {node_id: list(source_ids) for node_id, source_ids in state["node_evidence_map"].items()}
        for result, entry in zip(search_results, registered_entries):
            raw_metadata = dict(result.get("raw_metadata", {}) or {})
            for section_id in raw_metadata.get("outline_target_section_ids", []) or []:
                normalized_section_id = str(section_id).strip()
                if not normalized_section_id:
                    continue
                outline_target_evidence_map[normalized_section_id] = unique_preserve_order(
                    outline_target_evidence_map.get(normalized_section_id, []) + [entry.source_id]
                )
        all_outline_target_ids = [
            str(target["section_id"])
            for target in _build_outline_retrieval_targets(
                {
                    **state,
                    "outline_target_attempt_counts": outline_target_attempt_counts,
                    "outline_target_evidence_map": outline_target_evidence_map,
                }
            )
        ]
        covered_outline_target_ids = [
            section_id
            for section_id in all_outline_target_ids
            if outline_target_evidence_map.get(section_id)
        ]
        uncovered_outline_target_ids = [
            section_id
            for section_id in all_outline_target_ids
            if section_id not in set(covered_outline_target_ids)
        ]
        outline_coverage_ratio = (
            len(covered_outline_target_ids) / len(all_outline_target_ids)
            if all_outline_target_ids
            else 0.0
        )
        retrieval_diagnostic["covered_outline_target_ids"] = covered_outline_target_ids
        retrieval_diagnostic["uncovered_outline_target_ids"] = uncovered_outline_target_ids
        retrieval_diagnostic["outline_coverage_ratio"] = outline_coverage_ratio
        extra["outline_covered_targets"] = ", ".join(covered_outline_target_ids) or "none"
        extra["outline_uncovered_targets"] = ", ".join(uncovered_outline_target_ids) or "none"
        extra["outline_coverage_ratio"] = f"{outline_coverage_ratio:.2f}"
        global_seed_evidence_ids = unique_preserve_order(
            global_seed_evidence_ids + [entry.source_id for entry in registered_entries]
        )
        evidence_master_ledger = _update_evidence_master_ledger(
            state,
            node_id="GLOBAL",
            search_goals=outline_goals,
            node_evidence_ids=global_seed_evidence_ids,
            registered_entries=registered_entries,
        )
        next_iteration_count = state["iteration_count"]
        output_summary = (
            f"GLOBAL | {len(queries)} queries -> {len(global_seed_evidence_ids)} global seed evidence item(s)"
        )
    else:
        current_node = _get_current_node(state)
        section_contract = _get_section_contract(state, current_node)
        node_id = current_node["node_id"]
        node_memory_entry = _coerce_node_retrieval_memory_entry(node_retrieval_memory.get(node_id, {}))
        allowed_evidence_ids = unique_preserve_order(
            list(section_contract.get("allowed_evidence_ids") or state["node_evidence_map"].get(node_id, []))
        )
        existing_registry = EvidenceRegistry(state["evidence_registry"])
        evidence_cards = existing_registry.to_cards(allowed_evidence_ids)
        allowed_evidence_id_set = set(allowed_evidence_ids)
        # Global seed evidence is bound by Planner during outline refinement.
        # Node retrieval may only use the node's fixed bindings plus evidence
        # newly admitted by this baseline/targeted retrieval step.
        section_brief = _resolve_section_brief(section_contract, retrieval_mode)
        review_note = state["node_review_notes"].get(node_id, "").strip()
        postwrite_note = str(section_contract.get("postwrite_note", "")).strip()
        previous_draft = str(state["draft_sections"].get(node_id, "")).strip()
        extra = {"node_id": current_node["node_id"], "mode": retrieval_mode}
        if retrieval_mode == "baseline":
            extra["trigger"] = (
                "prewrite_gap"
                if bool(section_contract.get("prewrite_needs_baseline_retrieval", False))
                else "unspecified"
            )
        else:
            extra["trigger"] = "postwrite_recovery"
        remaining_budget = _jina_step_budget(
            runtime=runtime, state=state, retrieval_mode=retrieval_mode, node_id=node_label
        )
        retrieval_diagnostic["path"] = "node_batch"
        _verbose_print(runtime, "[RETRIEVER-BATCH] planning one complementary node query batch")
        prompt_payload = _run_retriever_prompt_mode(
            state=state,
            runtime=runtime,
            system_prompt=system_prompt,
            retrieval_mode=retrieval_mode,
            current_node=current_node,
            section_contract=section_contract,
            evidence_cards=evidence_cards,
            section_brief=section_brief,
            review_note=review_note,
            postwrite_note=postwrite_note,
            previous_draft=previous_draft,
            extra=extra,
            max_tavily_calls=remaining_budget,
        )
        status = str(prompt_payload["status"])
        extra = {key: str(value) for key, value in dict(prompt_payload["extra"]).items()}
        user_prompt = str(prompt_payload["user_prompt"])
        queries = list(prompt_payload["queries"])
        query_records = [dict(item) for item in prompt_payload.get("query_records", []) if isinstance(item, dict)]
        query_batch_diagnostics = dict(prompt_payload.get("query_batch_diagnostics", {}) or {})
        retrieval_diagnostic["query_schema_failure"] = bool(
            query_batch_diagnostics.get("schema_failure_seen", False)
        )
        retrieval_diagnostic["outline_query_generation_attempt_count"] = int(
            query_batch_diagnostics.get("generation_attempt_count", 0) or 0
        )
        retrieval_diagnostic["outline_query_regeneration_count"] = int(
            query_batch_diagnostics.get("regeneration_count", 0) or 0
        )
        retrieval_diagnostic["outline_query_repair_attempt_count"] = int(
            query_batch_diagnostics.get("repair_attempt_count", 0) or 0
        )
        retrieval_diagnostic["outline_query_repair_succeeded"] = bool(
            query_batch_diagnostics.get("repair_succeeded", False)
        )
        retrieval_diagnostic["outline_query_recovered"] = bool(
            query_batch_diagnostics.get("recovered", False)
        )
        retrieval_diagnostic["outline_query_attempt_errors"] = list(
            query_batch_diagnostics.get("attempt_errors", []) or []
        )
        retrieval_diagnostic["resource_blocked"] = bool(prompt_payload.get("resource_blocked", False))
        all_candidates = {
            f"F{index}": dict(item)
            for index, item in enumerate(prompt_payload["search_results"], start=1)
        }
        all_candidates, duplicate_candidate_url_count = _deduplicate_candidates_by_read_intent(all_candidates)
        retrieval_diagnostic["duplicate_candidate_url_count"] = duplicate_candidate_url_count
        usage_delta = dict(prompt_payload.get("usage_delta", {}) or {})
        step_jina_calls = max(0, int(usage_delta.get("tavily_call_count", usage_delta.get("jina_call_count", 0))))
        step_pubmed_calls = max(0, int(usage_delta.get("pubmed_call_count", 0)))
        retrieval_diagnostic["tool_calls"] = list(prompt_payload.get("tool_calls", []) or [])
        retrieval_diagnostic["tool_errors"] = list(prompt_payload.get("tool_errors", []) or [])
        retrieval_diagnostic["query_count"] = len(queries)
        retrieval_diagnostic["raw_url_count"] = len(prompt_payload["search_results"])
        retrieval_diagnostic["unique_candidate_count"] = len(all_candidates)
        if retrieval_mode == "targeted":
            # Guard only the postwrite targeted-retrieval no-op loop. A real
            # generated query resets the consecutive zero-query streak; an
            # empty targeted batch increments it for this node.
            if queries:
                node_targeted_zero_query_streaks[node_id] = 0
            else:
                node_targeted_zero_query_streaks[node_id] = (
                    int(node_targeted_zero_query_streaks.get(node_id, 0)) + 1
                )
            extra["targeted_zero_query_streak"] = str(
                node_targeted_zero_query_streaks.get(node_id, 0)
            )

        must_answer_questions = [
            str(question).strip()
            for question in section_contract.get("must_answer_questions", [])
            if str(question).strip()
        ]
        if all_candidates:
            admission_payload = _run_admission_review(
                runtime=runtime,
                candidates=all_candidates,
                node_label=str(current_node.get("node_id", "")),
                retrieval_mode=retrieval_mode,
                must_answer_questions=must_answer_questions,
                scope_context=_admission_scope_context(state, current_node),
                path="node_batch",
                conservative_on_failure=True,
                language=state_output_language(state),
            )
            candidate_records = list(admission_payload.get("candidate_records", []))
            admission_reviews = list(admission_payload.get("admission_reviews", []))
            coverage_gaps = list(admission_payload.get("coverage_gaps", []))
            hydration_payload = _run_hydration_and_final_admission(
                runtime=runtime,
                candidates=all_candidates,
                admission_reviews=admission_reviews,
                admitted_candidate_ids=list(admission_payload.get("admitted_candidate_ids", [])),
                node_label=str(current_node.get("node_id", "")),
                retrieval_mode=retrieval_mode,
                must_answer_questions=must_answer_questions,
                path="node_batch",
                current_node=current_node,
                section_contract=section_contract,
                node_memory_entry=node_memory_entry,
                language=state_output_language(state),
            )
            hydrated_candidate_records = list(hydration_payload.get("hydrated_candidates", []))
            reader_distillation_records = list(hydration_payload.get("reader_distillations", []))
            final_admission_records = list(hydration_payload.get("final_admission", []))
            node_memory_entry = _coerce_node_retrieval_memory_entry(
                hydration_payload.get("node_memory_entry", node_memory_entry)
            )
            memory_skipped_hydration_count = int(hydration_payload.get("memory_skipped_hydration_count", 0) or 0)
            coverage_gaps = unique_preserve_order(coverage_gaps + list(hydration_payload.get("coverage_gaps", [])))
            final_admitted_candidate_ids = list(hydration_payload.get("final_admitted_candidate_ids", []))
            search_results = [
                all_candidates[candidate_id]
                for candidate_id in final_admitted_candidate_ids
                if candidate_id in all_candidates
            ]
        else:
            admission_payload = {"final_json_error": "", "diagnostics": {}}
            hydration_payload = {}
            final_admitted_candidate_ids = []
            search_results = []

        retrieval_diagnostic["candidate_count"] = len(candidate_records)
        retrieval_diagnostic["selected_candidate_ids"] = list(final_admitted_candidate_ids)
        retrieval_diagnostic["candidate_records"] = list(candidate_records)
        retrieval_diagnostic["admission_reviews"] = list(admission_reviews)
        retrieval_diagnostic["hydrated_candidates"] = list(hydrated_candidate_records)
        retrieval_diagnostic["reader_distillations"] = list(reader_distillation_records)
        retrieval_diagnostic["final_admission"] = list(final_admission_records)
        retrieval_diagnostic["needs_reader"] = list(hydration_payload.get("needs_reader", []))
        retrieval_diagnostic["final_admission_format_error"] = str(
            hydration_payload.get("final_admission_format_error", "") or ""
        )
        retrieval_diagnostic["candidate_processing_concurrency"] = int(
            hydration_payload.get(
                "candidate_processing_concurrency",
                runtime.config.candidate_processing_concurrency,
            )
            or runtime.config.candidate_processing_concurrency
        )
        retrieval_diagnostic["distillation_count"] = int(hydration_payload.get("distillation_count", 0) or 0)
        retrieval_diagnostic["distillation_admit_recommendation_count"] = int(
            hydration_payload.get("distillation_admit_recommendation_count", 0) or 0
        )
        retrieval_diagnostic["distillation_reject_count"] = int(
            hydration_payload.get("distillation_reject_count", 0) or 0
        )
        retrieval_diagnostic["distillation_invalid_count"] = int(
            hydration_payload.get("distillation_invalid_count", 0) or 0
        )
        retrieval_diagnostic["hydrated_success_count"] = int(
            hydration_payload.get("hydrated_success_count", 0) or 0
        )
        retrieval_diagnostic["hydrated_skipped_count"] = int(
            hydration_payload.get("hydrated_skipped_count", 0) or 0
        )
        retrieval_diagnostic["hydrated_failed_count"] = int(
            hydration_payload.get("hydrated_failed_count", 0) or 0
        )
        retrieval_diagnostic["final_json_error"] = str(admission_payload.get("final_json_error", "") or "")
        admission_diag = dict(admission_payload.get("diagnostics", {}) or {})
        retrieval_diagnostic["admission_action_taken"] = str(admission_diag.get("admission_action_taken", "") or "")
        retrieval_diagnostic["repair_attempted"] = bool(admission_diag.get("repair_attempted", False))
        retrieval_diagnostic["repair_succeeded"] = bool(admission_diag.get("repair_succeeded", False))
        retrieval_diagnostic["admission_format_error"] = str(admission_diag.get("admission_format_error", "") or "")
        retrieval_diagnostic["fallback_admission_failed"] = bool(admission_diag.get("fallback_admission_failed", False))
        retrieval_diagnostic["admission_batch_count"] = int(admission_diag.get("admission_batch_count", 1) or 1)
        retrieval_diagnostic["admission_batch_size"] = int(
            admission_diag.get("admission_batch_size", runtime.config.admission_batch_candidate_limit)
            or runtime.config.admission_batch_candidate_limit
        )
        retrieval_diagnostic["admission_batch_failed_count"] = int(
            admission_diag.get("admission_batch_failed_count", 0) or 0
        )
        if coverage_gaps:
            extra["coverage_gaps"] = "; ".join(coverage_gaps[:4])
        if retrieval_diagnostic["needs_reader"]:
            extra["needs_reader"] = str(len(retrieval_diagnostic["needs_reader"]))
        registry = EvidenceRegistry(state["evidence_registry"])
        source_ids_before_registration = registry.source_ids()
        registered_entries = registry.register_results(search_results)
        source_ids_after_registration = registry.source_ids()
        new_source_id_set = source_ids_after_registration - source_ids_before_registration
        new_source_ids = unique_preserve_order(
            [
                entry.source_id
                for entry in registered_entries
                if entry.source_id in new_source_id_set
            ]
        )
        node_retrieval_memory[node_id] = _coerce_node_retrieval_memory_entry(node_memory_entry)
        current_node_final_admit_false_url_count = len(node_retrieval_memory[node_id].get("final_admit_false_urls", []))
        current_node_hydrated_failed_url_count = len(node_retrieval_memory[node_id].get("hydrated_failed_urls", []))
        node_evidence_map = {existing_node_id: list(source_ids) for existing_node_id, source_ids in state["node_evidence_map"].items()}
        node_evidence_ids_before = unique_preserve_order(
            list(node_evidence_map.get(current_node["node_id"], []))
        )
        node_evidence_id_set_before = set(node_evidence_ids_before)
        node_evidence_map[current_node["node_id"]] = unique_preserve_order(
            node_evidence_ids_before
            + [entry.source_id for entry in registered_entries]
        )
        evidence_master_ledger = _update_evidence_master_ledger(
            state,
            node_id=node_id,
            search_goals=list(section_contract.get("search_goals", [])),
            node_evidence_ids=node_evidence_map[current_node["node_id"]],
            registered_entries=registered_entries,
        )
        section_contracts = {
            existing_node_id: dict(contract)
            for existing_node_id, contract in state["section_contracts"].items()
        }
        updated_contract = dict(section_contract)
        updated_contract["allowed_evidence_ids"] = list(node_evidence_map[current_node["node_id"]])
        new_bound_source_ids = [
            source_id
            for source_id in node_evidence_map[current_node["node_id"]]
            if source_id not in node_evidence_id_set_before
        ]
        if retrieval_mode == "targeted":
            if new_bound_source_ids:
                node_postwrite_recovery_no_new_evidence_streaks[node_id] = 0
            else:
                node_postwrite_recovery_no_new_evidence_streaks[node_id] = (
                    int(node_postwrite_recovery_no_new_evidence_streaks.get(node_id, 0)) + 1
                )
            extra["postwrite_recovery_no_new_evidence_streak"] = str(
                node_postwrite_recovery_no_new_evidence_streaks.get(node_id, 0)
            )
        new_bound_source_id_set = set(new_bound_source_ids)
        returned_evidence_by_query: dict[str, list[dict[str, str]]] = {}
        returned_evidence_seen: dict[str, set[str]] = {}
        for result, entry in zip(search_results, registered_entries):
            if entry.source_id not in new_bound_source_id_set:
                continue
            metadata = dict(result.get("raw_metadata", {}) or {})
            intent_queries = unique_preserve_order(
                str(intent.get("query", "")).strip()
                for intent in _retrieval_intents_from_metadata(metadata)
                if str(intent.get("query", "")).strip()
            )
            if not intent_queries:
                fallback_query = str(metadata.get("retrieval_query", "")).strip()
                intent_queries = [fallback_query] if fallback_query else []
            for query in intent_queries:
                seen_source_ids = returned_evidence_seen.setdefault(query, set())
                if entry.source_id in seen_source_ids:
                    continue
                seen_source_ids.add(entry.source_id)
                returned_evidence_by_query.setdefault(query, []).append({
                    "source_id": entry.source_id,
                    "summary": truncate(str(entry.snippet), 320),
                })
        retrieval_diagnostic["query_history_records"] = [
            {
                "target_ids": list(item.get("target_ids", []) or []),
                "problem": str(item.get("problem", "")),
                "query": str(item.get("query", "")),
                "returned_evidence": list(
                    returned_evidence_by_query.get(str(item.get("query", "")), [])
                ),
            }
            for item in query_records
        ]
        if retrieval_mode == "baseline":
            node_baseline_retrieval_counts[node_id] = int(node_baseline_retrieval_counts.get(node_id, 0)) + 1
            if new_bound_source_ids:
                node_no_admission_counts[node_id] = 0
            else:
                node_no_admission_counts[node_id] = int(node_no_admission_counts.get(node_id, 0)) + 1
        current_node_baseline_attempts = int(node_baseline_retrieval_counts.get(node_id, 0))
        current_node_no_admission_rounds = int(node_no_admission_counts.get(node_id, 0))
        extra["new_evidence_count"] = str(len(new_source_ids))
        extra["new_bound_evidence_count"] = str(len(new_bound_source_ids))
        targeted_without_new_evidence = (
            retrieval_mode == "targeted"
            and not new_bound_source_ids
        )
        if targeted_without_new_evidence:
            # No-new-evidence is a retrieval result, not a terminal writing decision.
            # Return the unchanged draft and Analyst findings to Planner so it can
            # semantically decide whether the section can be repaired by rewrite or
            # whether recovery is genuinely exhausted.
            previous_note = str(section_contract.get("postwrite_note", "")).strip()
            no_evidence_note = "Targeted retrieval added no new bound evidence. Reassess the existing draft and already-bound evidence before deciding whether another retrieval or a rewrite is necessary."
            updated_contract["section_brief"] = (
                section_brief
                or postwrite_note
                or str(section_contract.get("section_goal", "")).strip()
                or str(section_contract.get("section_title", "")).strip()
            )
            updated_contract["prewrite_completed"] = True
            updated_contract["prewrite_ready_to_write"] = False
            updated_contract["prewrite_needs_baseline_retrieval"] = False
            updated_contract["evidence_limited"] = True
            updated_contract["postwrite_verdict"] = "fail"
            updated_contract["postwrite_failure_type"] = str(
                section_contract.get("postwrite_failure_type", "unresolved") or "unresolved"
            )
            updated_contract["postwrite_note"] = f"{previous_note} {no_evidence_note}".strip()
            updated_contract["recovery_action"] = "none"
            extra["targeted_no_evidence_action"] = "return_to_planner"
            retrieval_diagnostic["reasons"].append("targeted_no_new_bound_evidence_return_to_planner")
        else:
            updated_contract["selected_evidence_ids"] = []
            updated_contract["targeted_rewrite_required"] = False
            updated_contract["prewrite_completed"] = False
            updated_contract["prewrite_ready_to_write"] = False
            updated_contract["prewrite_needs_baseline_retrieval"] = False
        section_contracts[node_id] = updated_contract

        # Once the outline is finalized, a successful baseline/targeted binding
        # is runtime state, not a new Planner semantic decision. Keep all
        # writing-stage binding mirrors synchronized so the subsequent Planner,
        # Analyst, Retriever, and Writer read the same complete evidence window.
        if bool(state.get("outline_ready", False)):
            report_blueprint = copy.deepcopy(state.get("report_blueprint") or {})
            blueprint_node_evidence_ids = {
                str(existing_node_id): list(source_ids or [])
                for existing_node_id, source_ids in (report_blueprint.get("node_evidence_ids") or {}).items()
                if str(existing_node_id).strip()
            }
            blueprint_node_evidence_ids[node_id] = list(node_evidence_map[node_id])
            report_blueprint["node_evidence_ids"] = blueprint_node_evidence_ids

            outline_nodes = [dict(node) for node in state.get("outline_nodes", [])]
            for node in outline_nodes:
                if str(node.get("node_id", "")).strip() == node_id:
                    node["bound_evidence_ids"] = list(node_evidence_map[node_id])
                    break
        else:
            report_blueprint = state.get("report_blueprint", {})
            outline_nodes = state.get("outline_nodes", [])

        if retrieval_mode == "targeted":
            next_iteration_count = state["iteration_count"]
        else:
            next_iteration_count = state["iteration_count"] + 1
        output_summary = (
            f"{current_node['node_id']} | {len(queries)} queries -> "
            f"{len(node_evidence_map[current_node['node_id']])} bound evidence item(s)"
        )

    if not retrieval_diagnostic.get("candidate_records") and candidate_records:
        retrieval_diagnostic["candidate_records"] = list(candidate_records)
    if not retrieval_diagnostic.get("admission_reviews") and admission_reviews:
        retrieval_diagnostic["admission_reviews"] = list(admission_reviews)
    if not retrieval_diagnostic.get("hydrated_candidates") and hydrated_candidate_records:
        retrieval_diagnostic["hydrated_candidates"] = list(hydrated_candidate_records)
    if not retrieval_diagnostic.get("reader_distillations") and reader_distillation_records:
        retrieval_diagnostic["reader_distillations"] = list(reader_distillation_records)
    if int(retrieval_diagnostic.get("distillation_count", 0) or 0) == 0 and reader_distillation_records:
        retrieval_diagnostic["distillation_count"] = len(reader_distillation_records)
    if int(retrieval_diagnostic.get("distillation_admit_recommendation_count", 0) or 0) == 0:
        retrieval_diagnostic["distillation_admit_recommendation_count"] = sum(
            1
            for item in retrieval_diagnostic.get("reader_distillations", [])
            if _sanitize_distillation_recommendation(item.get("admission_recommendation")) == "admit"
        )
    if int(retrieval_diagnostic.get("distillation_reject_count", 0) or 0) == 0:
        retrieval_diagnostic["distillation_reject_count"] = sum(
            1
            for item in retrieval_diagnostic.get("reader_distillations", [])
            if _sanitize_distillation_recommendation(item.get("admission_recommendation")) == "reject"
        )
    if int(retrieval_diagnostic.get("distillation_invalid_count", 0) or 0) == 0:
        retrieval_diagnostic["distillation_invalid_count"] = sum(
            1
            for item in retrieval_diagnostic.get("reader_distillations", [])
            if str(item.get("distillation_status", "")).strip().lower() != "ok"
        )
    if int(retrieval_diagnostic.get("hydrated_success_count", 0) or 0) == 0 and hydrated_candidate_records:
        retrieval_diagnostic["hydrated_success_count"] = sum(
            1 for item in hydrated_candidate_records if str(item.get("status", "")).strip() == "hydrated"
        )
    if int(retrieval_diagnostic.get("hydrated_skipped_count", 0) or 0) == 0 and hydrated_candidate_records:
        retrieval_diagnostic["hydrated_skipped_count"] = sum(
            1 for item in hydrated_candidate_records if str(item.get("status", "")).strip() == "skipped"
        )
    if int(retrieval_diagnostic.get("hydrated_failed_count", 0) or 0) == 0 and hydrated_candidate_records:
        retrieval_diagnostic["hydrated_failed_count"] = sum(
            1 for item in hydrated_candidate_records if str(item.get("status", "")).strip() == "hydrate_failed"
        )
    if not retrieval_diagnostic.get("final_admission") and final_admission_records:
        retrieval_diagnostic["final_admission"] = list(final_admission_records)
    if (
        not retrieval_diagnostic.get("selected_candidate_ids")
        and final_admission_records
    ):
        retrieval_diagnostic["selected_candidate_ids"] = [
            str(item.get("candidate_id", "")).strip()
            for item in final_admission_records
            if bool(item.get("admit")) and str(item.get("candidate_id", "")).strip()
        ]
    if not retrieval_diagnostic.get("needs_reader"):
        retrieval_diagnostic["needs_reader"] = [
            dict(item)
            for item in admission_reviews
            if str(item.get("action", "")).strip().lower() == "hydrate"
        ]
    if int(retrieval_diagnostic.get("candidate_count", 0) or 0) == 0 and candidate_records:
        retrieval_diagnostic["candidate_count"] = len(candidate_records)
    retrieval_diagnostic["search_results_count"] = len(search_results)
    if status == "fallback":
        fallback_note = str(extra.get("reason", "")).strip() or str(extra.get("tool_mode_reason", "")).strip()
        if fallback_note:
            retrieval_diagnostic["reasons"].append(f"fallback_reason: {truncate(fallback_note, 200)}")
    if retrieval_mode == "outline_global" and len(search_results) == 0:
        retrieval_diagnostic["reasons"].append("outline_retrieval_empty")
    if retrieval_mode == "outline_global" and not global_seed_evidence_ids:
        retrieval_diagnostic["reasons"].append("global_seed_evidence_ids_empty")

    retrieval_usage_summary, usage_step_delta = _merge_retrieval_usage_summary(
        state,
        retrieval_mode=retrieval_mode,
        jina_delta=step_jina_calls,
        pubmed_delta=step_pubmed_calls,
    )
    extra["tavily_call_count"] = str(usage_step_delta["tavily_call_count"])
    extra["jina_call_count"] = str(usage_step_delta["jina_call_count"])
    extra["pubmed_call_count"] = str(usage_step_delta["pubmed_call_count"])
    extra["outline_tavily_call_count"] = str(usage_step_delta["outline_tavily_call_count"])
    extra["prewrite_tavily_call_count"] = str(usage_step_delta["prewrite_tavily_call_count"])
    extra["postwrite_tavily_call_count"] = str(usage_step_delta["postwrite_tavily_call_count"])
    extra["outline_global_retrieval_count"] = str(usage_step_delta["outline_global_retrieval_count"])
    extra["baseline_retrieval_count"] = str(usage_step_delta["baseline_retrieval_count"])
    extra["targeted_retrieval_count"] = str(usage_step_delta["targeted_retrieval_count"])
    extra["baseline_retrieval_attempts"] = str(current_node_baseline_attempts)
    extra["no_admission_rounds"] = str(current_node_no_admission_rounds)
    extra["memory_skipped_hydration_count"] = str(max(0, int(memory_skipped_hydration_count)))
    extra["distillation_count"] = str(
        max(
            0,
            int(
                retrieval_diagnostic.get(
                    "distillation_count",
                    len(reader_distillation_records),
                )
                or 0
            ),
        )
    )
    extra["distillation_admit_recommendation_count"] = str(
        max(0, int(retrieval_diagnostic.get("distillation_admit_recommendation_count", 0) or 0))
    )
    extra["final_admitted_count"] = str(len(search_results))
    extra["outline_query_generation_attempt_count"] = str(
        max(0, int(retrieval_diagnostic.get("outline_query_generation_attempt_count", 0) or 0))
    )
    extra["outline_query_regeneration_count"] = str(
        max(0, int(retrieval_diagnostic.get("outline_query_regeneration_count", 0) or 0))
    )
    extra["outline_query_repair_attempt_count"] = str(
        max(0, int(retrieval_diagnostic.get("outline_query_repair_attempt_count", 0) or 0))
    )
    extra["outline_query_repair_succeeded"] = (
        "true" if retrieval_diagnostic.get("outline_query_repair_succeeded") else "false"
    )
    extra["outline_query_recovered"] = (
        "true" if retrieval_diagnostic.get("outline_query_recovered") else "false"
    )
    for metric_name in (
        "search_result_candidate_count", "selected_url_count", "selected_valid_id_count",
        "pdf_skipped_count", "extraction_started_count", "extraction_succeeded_count",
        "extract_failed_count", "page_read_count", "reader_completed_count",
        "evidence_admitted_count",
    ):
        extra[metric_name] = str(max(0, int(retrieval_diagnostic.get(metric_name, 0) or 0)))
    extra["final_admit_false_url_count"] = str(current_node_final_admit_false_url_count)
    extra["hydrated_failed_url_count"] = str(current_node_hydrated_failed_url_count)
    next_evidence_gaps = unique_preserve_order(
        [str(item).strip() for item in state.get("evidence_gaps", []) if str(item).strip()]
    )
    if coverage_gaps:
        next_evidence_gaps = unique_preserve_order(next_evidence_gaps + coverage_gaps)
    retrieval_diagnostics = list(state.get("retrieval_diagnostics", []))
    retrieval_diagnostics.append(
        {
            "admission_policy": str(retrieval_diagnostic.get("admission_policy", "")),
            "retrieval_mode": str(retrieval_diagnostic.get("retrieval_mode", retrieval_mode)),
            "node_id": str(retrieval_diagnostic.get("node_id", node_label)),
            "path": str(retrieval_diagnostic.get("path", "unknown")),
            "tool_calls": [str(item) for item in retrieval_diagnostic.get("tool_calls", []) if str(item).strip()],
            "tool_errors": [str(item) for item in retrieval_diagnostic.get("tool_errors", []) if str(item).strip()],
            "candidate_count": int(retrieval_diagnostic.get("candidate_count", 0) or 0),
            "selected_candidate_ids": [
                str(item)
                for item in retrieval_diagnostic.get("selected_candidate_ids", [])
                if str(item).strip()
            ],
            "candidate_records": [
                dict(item)
                for item in retrieval_diagnostic.get("candidate_records", [])
                if isinstance(item, dict)
            ],
            "admission_reviews": [
                dict(item)
                for item in retrieval_diagnostic.get("admission_reviews", [])
                if isinstance(item, dict)
            ],
            "hydrated_candidates": [
                dict(item)
                for item in retrieval_diagnostic.get("hydrated_candidates", [])
                if isinstance(item, dict)
            ],
            "reader_distillations": [
                dict(item)
                for item in retrieval_diagnostic.get("reader_distillations", [])
                if isinstance(item, dict)
            ],
            "final_admission": [
                dict(item)
                for item in retrieval_diagnostic.get("final_admission", [])
                if isinstance(item, dict)
            ],
            "needs_reader": [
                dict(item)
                for item in retrieval_diagnostic.get("needs_reader", [])
                if isinstance(item, dict)
            ],
            "final_json_error": str(retrieval_diagnostic.get("final_json_error", "") or ""),
            "admission_action_taken": str(retrieval_diagnostic.get("admission_action_taken", "") or ""),
            "repair_attempted": bool(retrieval_diagnostic.get("repair_attempted", False)),
            "repair_succeeded": bool(retrieval_diagnostic.get("repair_succeeded", False)),
            "admission_format_error": str(retrieval_diagnostic.get("admission_format_error", "") or ""),
            "final_admission_format_error": str(retrieval_diagnostic.get("final_admission_format_error", "") or ""),
            "fallback_admission_failed": bool(retrieval_diagnostic.get("fallback_admission_failed", False)),
            "admission_batch_count": int(retrieval_diagnostic.get("admission_batch_count", 1) or 1),
            "admission_batch_size": int(
                retrieval_diagnostic.get("admission_batch_size", runtime.config.admission_batch_candidate_limit)
                or runtime.config.admission_batch_candidate_limit
            ),
            "candidate_processing_concurrency": int(
                retrieval_diagnostic.get(
                    "candidate_processing_concurrency",
                    runtime.config.candidate_processing_concurrency,
                )
                or runtime.config.candidate_processing_concurrency
            ),
            "admission_batch_failed_count": int(
                retrieval_diagnostic.get("admission_batch_failed_count", 0) or 0
            ),
            "distillation_count": int(retrieval_diagnostic.get("distillation_count", 0) or 0),
            "distillation_admit_recommendation_count": int(
                retrieval_diagnostic.get("distillation_admit_recommendation_count", 0) or 0
            ),
            "distillation_reject_count": int(retrieval_diagnostic.get("distillation_reject_count", 0) or 0),
            "distillation_invalid_count": int(retrieval_diagnostic.get("distillation_invalid_count", 0) or 0),
            "hydrated_success_count": int(retrieval_diagnostic.get("hydrated_success_count", 0) or 0),
            "hydrated_skipped_count": int(retrieval_diagnostic.get("hydrated_skipped_count", 0) or 0),
            "hydrated_failed_count": int(retrieval_diagnostic.get("hydrated_failed_count", 0) or 0),
            "duplicate_query_skip_count": int(retrieval_diagnostic.get("duplicate_query_skip_count", 0) or 0),
            "duplicate_candidate_url_count": int(
                retrieval_diagnostic.get("duplicate_candidate_url_count", 0) or 0
            ),
            "previously_visited_candidate_url_count": int(
                retrieval_diagnostic.get("previously_visited_candidate_url_count", 0) or 0
            ),
            "url_selector_mode": str(retrieval_diagnostic.get("url_selector_mode", "") or ""),
            "url_selector_selected_count": int(
                retrieval_diagnostic.get("url_selector_selected_count", 0) or 0
            ),
            "url_selector_limit": int(retrieval_diagnostic.get("url_selector_limit", 0) or 0),
            "search_results_per_query": int(
                retrieval_diagnostic.get("search_results_per_query", 0) or 0
            ),
            "outline_target_ids": [
                str(item)
                for item in retrieval_diagnostic.get("outline_target_ids", [])
                if str(item).strip()
            ],
            "outline_target_query_counts": {
                str(section_id): max(0, int(count or 0))
                for section_id, count in dict(
                    retrieval_diagnostic.get("outline_target_query_counts", {}) or {}
                ).items()
                if str(section_id).strip()
            },
            "covered_outline_target_ids": [
                str(item)
                for item in retrieval_diagnostic.get("covered_outline_target_ids", [])
                if str(item).strip()
            ],
            "uncovered_outline_target_ids": [
                str(item)
                for item in retrieval_diagnostic.get("uncovered_outline_target_ids", [])
                if str(item).strip()
            ],
            "outline_coverage_ratio": float(
                retrieval_diagnostic.get("outline_coverage_ratio", 0.0) or 0.0
            ),
            "search_result_candidate_count": int(retrieval_diagnostic.get("search_result_candidate_count", 0) or 0),
            "selected_url_count": int(retrieval_diagnostic.get("selected_url_count", 0) or 0),
            "selected_valid_id_count": int(retrieval_diagnostic.get("selected_valid_id_count", 0) or 0),
            "pdf_skipped_count": int(retrieval_diagnostic.get("pdf_skipped_count", 0) or 0),
            "extraction_started_count": int(retrieval_diagnostic.get("extraction_started_count", 0) or 0),
            "extraction_succeeded_count": int(retrieval_diagnostic.get("extraction_succeeded_count", 0) or 0),
            "extract_failed_count": int(retrieval_diagnostic.get("extract_failed_count", 0) or 0),
            "page_read_count": int(retrieval_diagnostic.get("page_read_count", 0) or 0),
            "reader_completed_count": int(retrieval_diagnostic.get("reader_completed_count", 0) or 0),
            "evidence_admitted_count": int(retrieval_diagnostic.get("evidence_admitted_count", 0) or 0),
            "query_count": int(retrieval_diagnostic.get("query_count", 0) or 0),
            "raw_url_count": int(retrieval_diagnostic.get("raw_url_count", 0) or 0),
            "unique_candidate_count": int(retrieval_diagnostic.get("unique_candidate_count", 0) or 0),
            "reader_success_count": int(retrieval_diagnostic.get("reader_success_count", 0) or 0),
            "admitted_source_count": int(retrieval_diagnostic.get("admitted_source_count", 0) or 0),
            "evidence_excerpt_count": int(retrieval_diagnostic.get("evidence_excerpt_count", 0) or 0),
            "source_yield": float(retrieval_diagnostic.get("source_yield", 0.0) or 0.0),
            "selecturl_precision": float(retrieval_diagnostic.get("selecturl_precision", 0.0) or 0.0),
            "reader_precision": float(retrieval_diagnostic.get("reader_precision", 0.0) or 0.0),
            "evidence_density": float(retrieval_diagnostic.get("evidence_density", 0.0) or 0.0),
            "outline_tavily_remaining_before_batch": int(
                retrieval_diagnostic.get("outline_tavily_remaining_before_batch", 0) or 0
            ),
            "query_history_records": [dict(item) for item in retrieval_diagnostic.get("query_history_records", []) if isinstance(item, dict)],
            "query_schema_failure": bool(retrieval_diagnostic.get("query_schema_failure", False)),
            "outline_query_generation_attempt_count": int(
                retrieval_diagnostic.get("outline_query_generation_attempt_count", 0) or 0
            ),
            "outline_query_regeneration_count": int(
                retrieval_diagnostic.get("outline_query_regeneration_count", 0) or 0
            ),
            "outline_query_repair_attempt_count": int(
                retrieval_diagnostic.get("outline_query_repair_attempt_count", 0) or 0
            ),
            "outline_query_repair_succeeded": bool(
                retrieval_diagnostic.get("outline_query_repair_succeeded", False)
            ),
            "outline_query_recovered": bool(
                retrieval_diagnostic.get("outline_query_recovered", False)
            ),
            "outline_query_attempt_errors": [
                str(item)
                for item in retrieval_diagnostic.get("outline_query_attempt_errors", [])
                if str(item).strip()
            ],
            "selecturl_schema_failure": bool(retrieval_diagnostic.get("selecturl_schema_failure", False)),
            "phase_status": str(retrieval_diagnostic.get("phase_status", "ok") or "ok"),
            "selection_outcome": str(retrieval_diagnostic.get("selection_outcome", "model_selection") or "model_selection"),
            "search_results_count": int(retrieval_diagnostic.get("search_results_count", 0) or 0),
            "reasons": [str(item) for item in retrieval_diagnostic.get("reasons", []) if str(item).strip()],
        }
    )

    _verbose_print(
        runtime,
        (
            f"[END] retriever mode={retrieval_mode} node={node_label} status={status} "
            f"step_calls=tavily:{usage_step_delta['tavily_call_count']},pubmed:{usage_step_delta['pubmed_call_count']} "
            f"total_calls=tavily:{retrieval_usage_summary['tavily_call_count']},"
            f"pubmed:{retrieval_usage_summary['pubmed_call_count']} "
            f"evidence={len(registry.to_state())} admitted={len(retrieval_diagnostic.get('selected_candidate_ids', []))}"
        ),
    )
    run_logs = state["run_logs"] + [
        build_node_log(
            node_name="retriever",
            started_at=started_at,
            input_summary=truncate(user_prompt),
            output_summary=output_summary,
            status=status,
            extra=extra,
        )
    ]
    outline_retrieval_round_pending = bool(state.get("outline_retrieval_round_pending", False))
    outline_retrieval_round_query_count = max(
        0, int(state.get("outline_retrieval_round_query_count", 0) or 0)
    )
    if retrieval_mode == "outline_global":
        outline_retrieval_round_query_count = max(
            0, int(retrieval_diagnostic.get("query_count", 0) or 0)
        )
        # Only an actually executed query batch starts a countable research
        # round.  A legal zero-query return still goes back through
        # Planner/Analyst, but it does not consume the round budget.
        outline_retrieval_round_pending = outline_retrieval_round_query_count > 0

    updates = {
        "retrieval_queries": (
            list(state["retrieval_queries"]) + list(queries)
            if retrieval_mode == "outline_global"
            else unique_preserve_order(state["retrieval_queries"] + queries)
        ),
        "evidence_registry": registry.to_state(),
        "node_evidence_map": node_evidence_map,
        "section_contracts": section_contracts if retrieval_mode != "outline_global" else state["section_contracts"],
        "evidence_master_ledger": evidence_master_ledger,
        "global_seed_evidence_ids": global_seed_evidence_ids,
        "outline_target_attempt_counts": outline_target_attempt_counts,
        "outline_target_evidence_map": outline_target_evidence_map,
        "outline_last_new_evidence_ids": outline_last_new_evidence_ids,
        "outline_retrieval_round_pending": outline_retrieval_round_pending,
        "outline_retrieval_round_query_count": outline_retrieval_round_query_count,
        "node_baseline_retrieval_counts": node_baseline_retrieval_counts,
        "node_no_admission_counts": node_no_admission_counts,
        "node_targeted_zero_query_streaks": node_targeted_zero_query_streaks,
        "node_postwrite_recovery_no_new_evidence_streaks": node_postwrite_recovery_no_new_evidence_streaks,
        "node_retrieval_memory": node_retrieval_memory,
        "iteration_count": next_iteration_count,
        "current_retrieval_mode": retrieval_mode,
        "targeted_retrieval_pending": False,
        "evidence_gaps": next_evidence_gaps,
        "retrieval_usage_summary": retrieval_usage_summary,
        "retrieval_diagnostics": retrieval_diagnostics,
        "run_logs": run_logs,
    }
    if retrieval_mode != "outline_global":
        updates["report_blueprint"] = report_blueprint
        updates["outline_nodes"] = outline_nodes
    persist_incremental_state(runtime.run_dir, {**state, **updates})
    return updates
