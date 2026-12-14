from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any


def _nonnegative_int(value: Any) -> int | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def extract_provider_token_usage(raw_usage: Any) -> dict[str, Any]:
    """Normalize provider-reported usage without re-tokenizing generated text."""
    if not isinstance(raw_usage, dict):
        return {
            "usage_available": False,
            "prompt_tokens": None,
            "completion_tokens": None,
            "cache_tokens": None,
            "total_tokens": None,
            "response_model": "",
            "generation_id": "",
        }

    prompt_tokens = _nonnegative_int(
        raw_usage.get("prompt_tokens")
        if raw_usage.get("prompt_tokens") is not None
        else raw_usage.get("input_tokens")
    )
    completion_tokens = _nonnegative_int(
        raw_usage.get("completion_tokens")
        if raw_usage.get("completion_tokens") is not None
        else raw_usage.get("output_tokens")
    )
    prompt_details = raw_usage.get("prompt_tokens_details")
    nested_cached_tokens = (
        prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    )
    cache_tokens = _nonnegative_int(
        raw_usage.get("prompt_cache_hit_tokens")
        if raw_usage.get("prompt_cache_hit_tokens") is not None
        else raw_usage.get("cache_read_input_tokens")
        if raw_usage.get("cache_read_input_tokens") is not None
        else raw_usage.get("cached_tokens")
        if raw_usage.get("cached_tokens") is not None
        else nested_cached_tokens
    )
    total_tokens = _nonnegative_int(raw_usage.get("total_tokens"))
    if total_tokens is None and (prompt_tokens is not None or completion_tokens is not None):
        total_tokens = int(prompt_tokens or 0) + int(completion_tokens or 0)

    return {
        "usage_available": completion_tokens is not None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cache_tokens": cache_tokens,
        "total_tokens": total_tokens,
        "response_model": str(raw_usage.get("_response_model", "") or ""),
        "generation_id": str(raw_usage.get("_generation_id", "") or ""),
    }


def append_writer_usage_record(
    history_by_node: dict[str, list[dict[str, Any]]] | None,
    *,
    node_id: str,
    mode: str,
    rewrite_count: int,
    status: str,
    raw_usage: Any,
    provider: str,
    configured_model: str,
    draft_character_count: int,
) -> dict[str, list[dict[str, Any]]]:
    """Append one Writer invocation and mark it as the currently selected draft for the node."""
    updated: dict[str, list[dict[str, Any]]] = {
        str(existing_node_id): [deepcopy(item) for item in records if isinstance(item, dict)]
        for existing_node_id, records in (history_by_node or {}).items()
        if isinstance(records, list)
    }
    node_key = str(node_id).strip()
    records = updated.setdefault(node_key, [])
    for record in records:
        record["selected_for_current_draft"] = False

    usage = extract_provider_token_usage(raw_usage)
    # A code-generated fallback is not represented by provider completion tokens.
    provider_tokens_match_selected_draft = str(status).strip().lower() == "ok"
    if not provider_tokens_match_selected_draft:
        usage["usage_available"] = False
        usage["completion_tokens"] = None

    records.append(
        {
            "node_id": node_key,
            "writer_invocation": len(records) + 1,
            "mode": str(mode or "initial"),
            "rewrite_count": max(0, int(rewrite_count or 0)),
            "status": str(status or "unknown"),
            "provider": str(provider or ""),
            "configured_model": str(configured_model or ""),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "selected_for_current_draft": True,
            "draft_character_count": max(0, int(draft_character_count or 0)),
            "provider_tokens_match_selected_draft": provider_tokens_match_selected_draft,
            **usage,
        }
    )
    return updated


def build_selected_writer_token_stats(
    *,
    draft_sections: dict[str, str] | None,
    writer_token_usage_by_node: dict[str, list[dict[str, Any]]] | None,
    included_node_ids: list[str] | None = None,
    node_titles: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Summarize provider-reported completion tokens for final selected Writer drafts.

    This intentionally does not tokenize final Markdown. The primary value is the sum of the
    completion_tokens reported for the latest Writer invocation whose draft is included in the
    final report. Headings, references, and postprocessor-generated text are outside this scope.
    """
    drafts = {
        str(node_id): str(text or "")
        for node_id, text in (draft_sections or {}).items()
        if str(node_id).strip() and str(text or "").strip()
    }
    if included_node_ids is None:
        selected_node_ids = list(drafts)
    else:
        selected_node_ids = []
        seen: set[str] = set()
        for value in included_node_ids:
            node_id = str(value).strip()
            if node_id and node_id in drafts and node_id not in seen:
                selected_node_ids.append(node_id)
                seen.add(node_id)

    histories = writer_token_usage_by_node or {}
    per_node: list[dict[str, Any]] = []
    selected_completion_sum = 0
    selected_nodes_with_usage = 0
    all_completion_sum = 0
    all_invocations = 0
    all_invocations_with_usage = 0

    for records in histories.values():
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            all_invocations += 1
            completion_tokens = _nonnegative_int(record.get("completion_tokens"))
            if completion_tokens is not None and bool(record.get("usage_available", False)):
                all_completion_sum += completion_tokens
                all_invocations_with_usage += 1

    for node_id in selected_node_ids:
        records = [
            deepcopy(record)
            for record in histories.get(node_id, [])
            if isinstance(record, dict)
        ]
        selected_record = next(
            (record for record in reversed(records) if bool(record.get("selected_for_current_draft", False))),
            records[-1] if records else None,
        )
        selected_completion_tokens = None
        usage_available = False
        selected_invocation = None
        selected_status = "missing"
        selected_model = ""
        if selected_record is not None:
            selected_invocation = _nonnegative_int(selected_record.get("writer_invocation"))
            selected_status = str(selected_record.get("status", "unknown") or "unknown")
            selected_model = str(
                selected_record.get("response_model")
                or selected_record.get("configured_model")
                or ""
            )
            candidate_tokens = _nonnegative_int(selected_record.get("completion_tokens"))
            usage_available = bool(selected_record.get("usage_available", False)) and candidate_tokens is not None
            if usage_available:
                selected_completion_tokens = int(candidate_tokens)
                selected_completion_sum += int(candidate_tokens)
                selected_nodes_with_usage += 1

        node_all_tokens = 0
        node_invocations_with_usage = 0
        for record in records:
            value = _nonnegative_int(record.get("completion_tokens"))
            if value is not None and bool(record.get("usage_available", False)):
                node_all_tokens += value
                node_invocations_with_usage += 1

        per_node.append(
            {
                "node_id": node_id,
                "title": str((node_titles or {}).get(node_id, "") or node_id),
                "included_in_final_report": True,
                "writer_invocation_count": len(records),
                "writer_invocations_with_usage": node_invocations_with_usage,
                "selected_writer_invocation": selected_invocation,
                "selected_status": selected_status,
                "selected_model": selected_model,
                "selected_completion_tokens": selected_completion_tokens,
                "selected_usage_available": usage_available,
                "all_writer_completion_tokens": node_all_tokens,
                "discarded_writer_completion_tokens": (
                    node_all_tokens - int(selected_completion_tokens or 0)
                ),
            }
        )

    selected_node_count = len(selected_node_ids)
    missing_node_ids = [
        item["node_id"] for item in per_node if not bool(item["selected_usage_available"])
    ]
    coverage_ratio = (
        selected_nodes_with_usage / selected_node_count if selected_node_count else 1.0
    )
    discarded_completion_tokens = max(0, all_completion_sum - selected_completion_sum)

    return {
        "metric_name": "final_selected_writer_completion_tokens",
        "method": "provider_reported_completion_tokens",
        "estimated": True,
        "scope": "final_selected_writer_drafts_only",
        "total": {
            "token_count": selected_completion_sum,
            "method": "selected_writer_completion_tokens",
            "estimated": True,
            "selected_node_count": selected_node_count,
            "selected_nodes_with_usage": selected_nodes_with_usage,
            "selected_nodes_missing_usage": len(missing_node_ids),
            "usage_coverage_ratio": coverage_ratio,
        },
        "writer_generation": {
            "all_writer_completion_tokens": all_completion_sum,
            "discarded_writer_completion_tokens": discarded_completion_tokens,
            "writer_invocation_count": all_invocations,
            "writer_invocations_with_usage": all_invocations_with_usage,
        },
        "missing_usage_node_ids": missing_node_ids,
        "sections": per_node,
        "note": (
            "The primary token count is the sum of provider-reported completion_tokens for the "
            "latest Writer draft included for each node. It excludes report headings, references, "
            "citation renumbering, and other text generated by postprocessing, so it is an "
            "approximation of final report length rather than a re-tokenization of final Markdown."
        ),
    }
