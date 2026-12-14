from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from app.utils.logging import truncate
from app.utils.text import unique_preserve_order

_CURRENT_STAGE_ID: ContextVar[str | None] = ContextVar("experiment_stage_id", default=None)
_CURRENT_STAGE_NAME: ContextVar[str | None] = ContextVar("experiment_stage_name", default=None)

TASK_COLUMNS = ["record_type", "run_id", "attempt", "execution_mode", "task_number", "user_query", "model_config_json", "run_params_json", "started_at", "ended_at", "duration_ms", "final_status", "output_dir", "final_report_path", "llm_call_count", "search_call_count", "input_tokens", "output_tokens", "cache_tokens", "total_cost", "warnings_json"]
STAGE_COLUMNS = ["run_id", "attempt", "stage_id", "node_name", "chapter_id", "stage_kind", "started_at", "ended_at", "duration_ms", "status", "model_provider", "model_name", "llm_call_count", "input_tokens", "output_tokens", "cache_tokens", "total_tokens", "cost", "tool_call_count", "search_call_count", "search_result_candidate_count", "selected_url_count", "selected_valid_id_count", "pdf_skipped_count", "extraction_started_count", "extraction_succeeded_count", "extract_failed_count", "page_read_count", "reader_completed_count", "candidate_count", "evidence_candidate_count", "evidence_admitted_count", "evidence_hydrated_count", "evidence_bound_count", "evidence_cited_count", "extra_json"]
TOOL_COLUMNS = ["run_id", "attempt", "stage_id", "tool_name", "tool_kind", "started_at", "ended_at", "duration_ms", "status", "query", "candidate_count", "page_read_count", "credits", "error", "extra_json"]
OUTLINE_ROUND_COLUMNS = ["task_id", "run_id", "timestamp", "outline_round", "outline_version", "planner_mode", "planner_action", "outline_status", "leaf_node_count", "top_level_section_count", "total_bound_evidence_count", "new_evidence_count_since_previous_outline", "query_count_since_previous_outline", "analyst_verdict_available", "analyst_verdict", "termination_reason", "outline_text_hash", "current_outline_path", "evidence_none_node_count", "node_ids_json", "added_node_ids_json", "removed_node_ids_json", "tool_call_count", "input_tokens", "output_tokens", "total_tokens"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None = None) -> str:
    return (dt or utc_now()).replace(microsecond=0).isoformat()


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def append_csv(path: Path, columns: list[str], row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow({key: _csv_value(row.get(key, "")) for key in columns})
        handle.flush()


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        handle.flush()


def _to_int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _to_nonnegative_float_or_none(value: Any) -> float | None:
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def safe_public_config(payload: Any) -> Any:
    if isinstance(payload, dict):
        safe: dict[str, Any] = {}
        for key, value in payload.items():
            lowered = str(key).lower()
            if "api_key" in lowered or lowered in {"key", "authorization", "password", "secret", "token"}:
                safe[key] = bool(value)
            else:
                safe[key] = safe_public_config(value)
        return safe
    if isinstance(payload, list):
        return [safe_public_config(item) for item in payload]
    return payload


def extract_usage(raw_usage: Any) -> dict[str, Any]:
    if not isinstance(raw_usage, dict):
        return {"input_tokens": None, "output_tokens": None, "cache_tokens": None, "total_tokens": None, "reported_cost": None, "upstream_inference_cost": None, "resolved_model": "", "generation_id": "", "finish_reason": "", "raw_usage": None, "warning": "LLM response did not include a usage object."}
    input_tokens = _to_int_or_none(raw_usage.get("prompt_tokens") if raw_usage.get("prompt_tokens") is not None else raw_usage.get("input_tokens"))
    output_tokens = _to_int_or_none(raw_usage.get("completion_tokens") if raw_usage.get("completion_tokens") is not None else raw_usage.get("output_tokens"))
    prompt_details = raw_usage.get("prompt_tokens_details")
    nested_cached_tokens = prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    cache_tokens = _to_int_or_none(raw_usage.get("prompt_cache_hit_tokens") if raw_usage.get("prompt_cache_hit_tokens") is not None else raw_usage.get("cache_read_input_tokens") if raw_usage.get("cache_read_input_tokens") is not None else raw_usage.get("cached_tokens") if raw_usage.get("cached_tokens") is not None else nested_cached_tokens)
    total_tokens = _to_int_or_none(raw_usage.get("total_tokens"))
    if total_tokens is None and (input_tokens is not None or output_tokens is not None):
        total_tokens = int(input_tokens or 0) + int(output_tokens or 0)
    cost_details = raw_usage.get("cost_details")
    upstream_inference_cost = (
        _to_nonnegative_float_or_none(cost_details.get("upstream_inference_cost"))
        if isinstance(cost_details, dict)
        else None
    )
    warning = "" if input_tokens is not None or output_tokens is not None else "Usage object did not expose token counts."
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_tokens": cache_tokens,
        "total_tokens": total_tokens,
        "reported_cost": _to_nonnegative_float_or_none(raw_usage.get("cost")),
        "upstream_inference_cost": upstream_inference_cost,
        "resolved_model": str(raw_usage.get("_response_model", "") or ""),
        "generation_id": str(raw_usage.get("_generation_id", "") or ""),
        "finish_reason": str(raw_usage.get("_finish_reason", "") or ""),
        "raw_usage": raw_usage,
        "warning": warning,
    }

@dataclass
class PriceSnapshot:
    path: Path | None
    currency: str = "USD"
    default_unit_tokens: int = 1_000_000
    models: dict[str, dict[str, Any]] = field(default_factory=dict)
    loaded: bool = False
    warning: str = ""
    snapshot_date: str = ""

    @classmethod
    def load(cls, path: Path | None) -> "PriceSnapshot":
        if path is None:
            return cls(path=None, warning="No model price snapshot path configured.")
        payload = _read_json(path, None)
        if not isinstance(payload, dict):
            return cls(path=path, warning=f"Model price snapshot not found or invalid: {path}")
        return cls(
            path=path,
            currency=str(payload.get("currency", "USD") or "USD"),
            default_unit_tokens=max(1, int(payload.get("default_unit_tokens", 1_000_000) or 1_000_000)),
            models=dict(payload.get("models", {}) or {}),
            loaded=True,
            snapshot_date=str(payload.get("snapshot_date", "") or ""),
        )

    def price_for(self, provider: str, model: str) -> dict[str, Any] | None:
        for key in (f"{provider}/{model}", model, f"{provider}:default", "default"):
            item = self.models.get(key)
            if isinstance(item, dict):
                return item
        return None

    def estimate_cost(self, *, provider: str, model: str, usage: dict[str, Any]) -> tuple[float, str]:
        price = self.price_for(provider, model)
        if not price:
            return 0.0, f"No price entry for {provider}/{model}; cost recorded as 0."
        unit = max(1, int(price.get("unit_tokens", self.default_unit_tokens) or self.default_unit_tokens))
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        cache_tokens = usage.get("cache_tokens")
        billable_input = int(input_tokens or 0)
        cache_count = int(cache_tokens or 0)
        if input_tokens is not None and cache_tokens is not None:
            billable_input = max(0, int(input_tokens) - cache_count)
        cost = (
            billable_input * _to_float(price.get("input"))
            + int(output_tokens or 0) * _to_float(price.get("output"))
            + cache_count * _to_float(price.get("cache"))
        ) / unit
        return cost, ""


@dataclass
class StageAggregate:
    stage_id: str
    node_name: str
    chapter_id: str
    stage_kind: str
    started_at: str
    start_perf: float
    llm_call_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_tokens: int = 0
    total_tokens: int = 0
    cost: float = 0.0
    tool_call_count: int = 0
    search_call_count: int = 0
    page_read_count: int = 0
    candidate_count: int = 0
    providers: set[str] = field(default_factory=set)
    models: set[str] = field(default_factory=set)


class ExperimentRecorder:
    def __init__(self, *, run_dir: Path, enabled: bool = True, price_snapshot_path: Path | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.enabled = bool(enabled)
        self.root = self.run_dir / "experiment"
        self.meta_path = self.root / "run_meta.json"
        self.task_csv = self.root / "task_runs.csv"
        self.stage_csv = self.root / "stage_calls.csv"
        self.tool_csv = self.root / "tool_calls.csv"
        self.outline_round_csv = self.root / "outline_rounds.csv"
        self.llm_jsonl = self.root / "llm_calls.jsonl"
        self.events_jsonl = self.root / "chapter_events.jsonl"
        self.warning_jsonl = self.root / "warnings.jsonl"
        self.page_reads_jsonl = self.root / "page_reads.jsonl"
        self.active_stage_path = self.root / "active_stage.json"
        self.price_snapshot = PriceSnapshot.load(price_snapshot_path)
        self._stages: dict[str, StageAggregate] = {}
        self._lock = threading.RLock()
        self._meta = self._load_or_create_meta()
        if self.enabled and self.price_snapshot.warning:
            self.warn("pricing", self.price_snapshot.warning)

    @property
    def run_id(self) -> str:
        return str(self._meta.get("run_id"))

    @property
    def attempt(self) -> int:
        return int(self._meta.get("attempt", 1) or 1)

    def _load_or_create_meta(self) -> dict[str, Any]:
        meta = _read_json(self.meta_path, {})
        if not isinstance(meta, dict):
            meta = {}
        if not meta.get("run_id"):
            meta["run_id"] = str(uuid.uuid4())
            meta["attempt"] = 0
            meta["created_at"] = iso()
        return meta

    def _attempt_has_final(self, attempt: int) -> bool:
        if not self.task_csv.exists():
            return False
        try:
            with self.task_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                return any(
                    row.get("record_type") == "final"
                    and int(row.get("attempt") or 0) == attempt
                    for row in csv.DictReader(handle)
                )
        except (OSError, ValueError, TypeError):
            return False

    def _stage_has_row(self, stage_id: str) -> bool:
        if not stage_id or not self.stage_csv.exists():
            return False
        try:
            with self.stage_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                return any(row.get("stage_id") == stage_id for row in csv.DictReader(handle))
        except OSError:
            return False

    def _persisted_stage_usage(self, stage_id: str) -> dict[str, Any]:
        usage = {
            "llm_call_count": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_tokens": 0,
            "total_tokens": 0,
            "cost": 0.0,
            "providers": set(),
            "models": set(),
            "tool_call_count": 0,
            "search_call_count": 0,
            "page_read_count": 0,
            "candidate_count": 0,
        }
        if self.llm_jsonl.exists():
            try:
                with self.llm_jsonl.open("r", encoding="utf-8-sig") as handle:
                    for line in handle:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if row.get("stage_id") != stage_id:
                            continue
                        usage["llm_call_count"] += 1
                        usage["input_tokens"] += int(row.get("input_tokens") or 0)
                        usage["output_tokens"] += int(row.get("output_tokens") or 0)
                        usage["cache_tokens"] += int(row.get("cache_tokens") or 0)
                        usage["total_tokens"] += int(row.get("total_tokens") or 0)
                        usage["cost"] += _to_float(row.get("cost"))
                        if row.get("provider"):
                            usage["providers"].add(str(row.get("provider")))
                        if row.get("model"):
                            usage["models"].add(str(row.get("model")))
            except OSError:
                pass
        if self.tool_csv.exists():
            try:
                with self.tool_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        if row.get("stage_id") != stage_id:
                            continue
                        usage["tool_call_count"] += 1
                        if str(row.get("tool_kind", "")).strip().lower() == "search":
                            usage["search_call_count"] += 1
                        usage["page_read_count"] += int(row.get("page_read_count") or 0)
                        usage["candidate_count"] += int(row.get("candidate_count") or 0)
            except OSError:
                pass
        return usage

    def _write_active_stage_marker(self, aggregate: StageAggregate, state: dict[str, Any]) -> None:
        marker = {
            "stage_id": aggregate.stage_id,
            "attempt": self.attempt,
            "node_name": aggregate.node_name,
            "chapter_id": aggregate.chapter_id,
            "stage_kind": aggregate.stage_kind,
            "started_at": aggregate.started_at,
            "evidence": _stage_evidence_counts(aggregate.chapter_id, state),
        }
        _write_json(self.active_stage_path, marker)

    def _clear_active_stage_marker(self, stage_id: str) -> None:
        marker = _read_json(self.active_stage_path, {})
        if isinstance(marker, dict) and marker.get("stage_id") == stage_id:
            try:
                self.active_stage_path.unlink()
            except OSError:
                pass

    def _close_unfinished_stage(self) -> None:
        marker = _read_json(self.active_stage_path, {})
        if not isinstance(marker, dict):
            return
        stage_id = str(marker.get("stage_id", "")).strip()
        if not stage_id:
            return
        if self._stage_has_row(stage_id):
            self._clear_active_stage_marker(stage_id)
            return
        started_at = str(marker.get("started_at", ""))
        start = _parse_iso(started_at)
        duration_ms = int((utc_now() - start).total_seconds() * 1000) if start else 0
        usage = self._persisted_stage_usage(stage_id)
        evidence = dict(marker.get("evidence", {}) or {})
        warning = "Previous attempt ended during this stage; marked interrupted during resume."
        append_csv(self.stage_csv, STAGE_COLUMNS, {
            "run_id": self.run_id,
            "attempt": int(marker.get("attempt") or self._meta.get("attempt", 0) or 0),
            "stage_id": stage_id,
            "node_name": marker.get("node_name", ""),
            "chapter_id": marker.get("chapter_id", ""),
            "stage_kind": marker.get("stage_kind", ""),
            "started_at": started_at,
            "ended_at": iso(),
            "duration_ms": duration_ms,
            "status": "interrupted",
            "model_provider": ";".join(sorted(usage["providers"])),
            "model_name": ";".join(sorted(usage["models"])),
            "llm_call_count": usage["llm_call_count"],
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "cache_tokens": usage["cache_tokens"],
            "total_tokens": usage["total_tokens"],
            "cost": f"{usage['cost']:.8f}",
            "tool_call_count": usage["tool_call_count"],
            "search_call_count": usage["search_call_count"],
            "page_read_count": usage["page_read_count"],
            "candidate_count": usage["candidate_count"],
            **evidence,
            "extra_json": {"warning": warning},
        })
        self.warn("resume", warning, {"stage_id": stage_id, "node_name": marker.get("node_name", "")})
        self._clear_active_stage_marker(stage_id)

    def _close_unfinished_attempt(self) -> None:
        previous_attempt = int(self._meta.get("attempt", 0) or 0)
        if previous_attempt <= 0 or self._attempt_has_final(previous_attempt):
            return
        ended_at = iso()
        start = _parse_iso(str(self._meta.get("task_started_at", ended_at)))
        duration_ms = int((utc_now() - start).total_seconds() * 1000) if start else 0
        totals = self.compute_totals()
        warning = "Previous attempt ended without end_task; marked partial_completed during resume."
        append_csv(self.task_csv, TASK_COLUMNS, {
            "record_type": "final", "run_id": self.run_id, "attempt": previous_attempt,
            "execution_mode": "resume" if self._meta.get("resumed") else "fresh",
            "task_number": self.run_dir.name, "user_query": self._meta.get("user_query", ""),
            "started_at": self._meta.get("task_started_at", ""), "ended_at": ended_at,
            "duration_ms": duration_ms, "final_status": "partial_completed", "output_dir": str(self.run_dir.resolve()),
            "final_report_path": "", "llm_call_count": totals["llm_call_count"],
            "search_call_count": totals["search_call_count"], "input_tokens": totals["input_tokens"],
            "output_tokens": totals["output_tokens"], "cache_tokens": totals["cache_tokens"],
            "total_cost": f"{totals['total_cost']:.8f}", "warnings_json": [warning],
        })
        self._meta["latest_status"] = "partial_completed"
        self._meta["latest_ended_at"] = ended_at
        self.warn("resume", warning, {"attempt": previous_attempt})

    def start_task(self, *, user_query: str, model_config: dict[str, Any], run_params: dict[str, Any], output_dir: Path, resumed: bool) -> None:
        if not self.enabled:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        self._close_unfinished_stage()
        self._close_unfinished_attempt()
        self._meta["attempt"] = int(self._meta.get("attempt", 0) or 0) + 1
        self._meta.setdefault("task_started_at", iso())
        self._meta["latest_attempt_started_at"] = iso()
        self._meta["user_query"] = user_query
        self._meta["original_query"] = user_query
        self._meta["task_id"] = os.getenv("EXPERIMENT_TASK_ID", self.run_dir.name)
        self._meta["dataset_name"] = os.getenv("EXPERIMENT_DATASET_NAME", "manual_acceptance")
        self._meta["dataset_version"] = os.getenv("EXPERIMENT_DATASET_VERSION", "unknown")
        self._meta["code_commit"] = _git_commit(self.run_dir)
        self._meta["code_version"] = os.getenv("EXPERIMENT_CODE_VERSION", self._meta.get("code_commit") or "unknown")
        self._meta["run_config_snapshot"] = safe_public_config(run_params)
        self._meta["agent_model_config"] = safe_public_config(model_config)
        self._meta["price_snapshot_path"] = str(self.price_snapshot.path.resolve()) if self.price_snapshot.path else ""
        self._meta["price_snapshot_date"] = self.price_snapshot.snapshot_date
        self._meta["output_dir"] = str(Path(output_dir).resolve())
        self._meta["resumed"] = bool(resumed)
        _write_json(self.meta_path, self._meta)
        append_csv(self.task_csv, TASK_COLUMNS, {
            "record_type": "start", "run_id": self.run_id, "attempt": self.attempt,
            "execution_mode": "resume" if resumed else "fresh", "task_number": self.run_dir.name,
            "user_query": user_query, "model_config_json": safe_public_config(model_config),
            "run_params_json": run_params, "started_at": self._meta["latest_attempt_started_at"],
            "final_status": "resumed" if resumed else "started", "output_dir": str(Path(output_dir).resolve()),
        })

    def end_task(self, *, final_status: str, final_report_path: str = "", warnings: list[str] | None = None) -> None:
        if not self.enabled:
            return
        ended_at = iso()
        start = _parse_iso(str(self._meta.get("task_started_at", ended_at)))
        duration_ms = int((utc_now() - start).total_seconds() * 1000) if start else 0
        totals = self.compute_totals()
        append_csv(self.task_csv, TASK_COLUMNS, {
            "record_type": "final", "run_id": self.run_id, "attempt": self.attempt,
            "execution_mode": "resume" if self._meta.get("resumed") else "fresh",
            "task_number": self.run_dir.name, "user_query": self._meta.get("user_query", ""),
            "started_at": self._meta.get("task_started_at", ""), "ended_at": ended_at,
            "duration_ms": duration_ms, "final_status": final_status, "output_dir": str(self.run_dir.resolve()),
            "final_report_path": final_report_path, "llm_call_count": totals["llm_call_count"],
            "search_call_count": totals["search_call_count"], "input_tokens": totals["input_tokens"],
            "output_tokens": totals["output_tokens"], "cache_tokens": totals["cache_tokens"],
            "total_cost": f"{totals['total_cost']:.8f}", "warnings_json": warnings or [],
        })
        self._meta["latest_status"] = final_status
        self._meta["latest_ended_at"] = ended_at
        metrics_path = Path(final_report_path).with_name("final_report_metrics.json") if final_report_path else None
        if metrics_path is not None:
            final_report_token_stats = _read_json(metrics_path, {})
            if isinstance(final_report_token_stats, dict) and final_report_token_stats:
                self._meta["final_report_token_stats"] = final_report_token_stats
                total_stats = dict(final_report_token_stats.get("total", {}) or {})
                generation_stats = dict(final_report_token_stats.get("writer_generation", {}) or {})
                selected_writer_tokens = int(total_stats.get("token_count", 0) or 0)
                self._meta["final_selected_writer_tokens"] = selected_writer_tokens
                self._meta["all_writer_completion_tokens"] = int(
                    generation_stats.get("all_writer_completion_tokens", 0) or 0
                )
                self._meta["discarded_writer_completion_tokens"] = int(
                    generation_stats.get("discarded_writer_completion_tokens", 0) or 0
                )
                self._meta["selected_writer_token_usage_coverage_ratio"] = float(
                    total_stats.get("usage_coverage_ratio", 0) or 0
                )
                # Legacy aliases retained for consumers that already read these fields.
                self._meta["final_report_token_count"] = selected_writer_tokens
                self._meta["final_report_token_method"] = str(total_stats.get("method", "") or "")
        _write_json(self.meta_path, self._meta)

    @contextmanager
    def stage(self, *, node_name: str, state: dict[str, Any] | None = None) -> Iterator[str]:
        if not self.enabled:
            yield ""
            return
        chapter_id = _current_chapter_id(state or {})
        stage_kind = _stage_kind(node_name, state or {})
        stage_id = str(uuid.uuid4())
        self._stages[stage_id] = StageAggregate(stage_id, node_name, chapter_id, stage_kind, iso(), time.perf_counter())
        self._write_active_stage_marker(self._stages[stage_id], state or {})
        token_id = _CURRENT_STAGE_ID.set(stage_id)
        token_name = _CURRENT_STAGE_NAME.set(node_name)
        try:
            yield stage_id
        finally:
            _CURRENT_STAGE_ID.reset(token_id)
            _CURRENT_STAGE_NAME.reset(token_name)

    def finish_stage(self, *, stage_id: str, status: str, state_before: dict[str, Any], state_after: dict[str, Any] | None, error: str = "") -> None:
        if not self.enabled or not stage_id:
            return
        aggregate = self._stages.pop(stage_id, None)
        if aggregate is None:
            return
        after = state_after or state_before
        evidence = _stage_evidence_counts(aggregate.chapter_id, after)
        retrieval_metrics: dict[str, int] = {}
        if aggregate.node_name == "retriever":
            diagnostics = [item for item in (after.get("retrieval_diagnostics", []) or []) if isinstance(item, dict)]
            latest = diagnostics[-1] if diagnostics else {}
            for key in (
                "search_result_candidate_count", "selected_url_count", "selected_valid_id_count",
                "pdf_skipped_count", "extraction_started_count", "extraction_succeeded_count",
                "extract_failed_count", "page_read_count", "reader_completed_count",
                "evidence_admitted_count",
            ):
                try:
                    retrieval_metrics[key] = max(0, int(latest.get(key, 0) or 0))
                except (TypeError, ValueError):
                    retrieval_metrics[key] = 0
        append_csv(self.stage_csv, STAGE_COLUMNS, {
            "run_id": self.run_id, "attempt": self.attempt, "stage_id": stage_id,
            "node_name": aggregate.node_name, "chapter_id": aggregate.chapter_id,
            "stage_kind": aggregate.stage_kind, "started_at": aggregate.started_at, "ended_at": iso(),
            "duration_ms": int((time.perf_counter() - aggregate.start_perf) * 1000), "status": status,
            "model_provider": ";".join(sorted(aggregate.providers)), "model_name": ";".join(sorted(aggregate.models)),
            "llm_call_count": aggregate.llm_call_count, "input_tokens": aggregate.input_tokens,
            "output_tokens": aggregate.output_tokens, "cache_tokens": aggregate.cache_tokens,
            "total_tokens": aggregate.total_tokens, "cost": f"{aggregate.cost:.8f}",
            "tool_call_count": aggregate.tool_call_count, "search_call_count": aggregate.search_call_count,
            "search_result_candidate_count": retrieval_metrics.get("search_result_candidate_count", 0),
            "selected_url_count": retrieval_metrics.get("selected_url_count", 0),
            "selected_valid_id_count": retrieval_metrics.get("selected_valid_id_count", 0),
            "pdf_skipped_count": retrieval_metrics.get("pdf_skipped_count", 0),
            "extraction_started_count": retrieval_metrics.get("extraction_started_count", 0),
            "extraction_succeeded_count": retrieval_metrics.get("extraction_succeeded_count", 0),
            "extract_failed_count": retrieval_metrics.get("extract_failed_count", 0),
            "page_read_count": retrieval_metrics.get("page_read_count", aggregate.page_read_count),
            "reader_completed_count": retrieval_metrics.get("reader_completed_count", 0),
            "candidate_count": aggregate.candidate_count,
            **evidence,
            "evidence_admitted_count": retrieval_metrics.get("evidence_admitted_count", evidence.get("evidence_admitted_count", 0)),
            "extra_json": {"error": error} if error else {},
        })
        if aggregate.node_name == "planner" and status == "ok":
            self._record_outline_round(stage_id=stage_id, before=state_before, after=after)
        self._clear_active_stage_marker(stage_id)
        self.record_stage_events(aggregate.node_name, aggregate.chapter_id, stage_id, state_before, after, status=status, error=error)

    def record_llm_call(self, *, role: str, provider: str, model: str, method: str, started_at: str, duration_ms: int, status: str, raw_usage: Any, error: str = "") -> None:
        if not self.enabled:
            return
        with self._lock:
            stage_id = _CURRENT_STAGE_ID.get() or ""
            usage = extract_usage(raw_usage)
            reported_cost = usage["reported_cost"]
            if reported_cost is not None:
                cost = float(reported_cost)
                cost_source = "provider_usage"
                price_warning = ""
            else:
                cost, price_warning = self.price_snapshot.estimate_cost(provider=provider, model=model, usage=usage)
                cost_source = "price_snapshot"
            append_jsonl(self.llm_jsonl, {
                "event_type": "llm_call", "run_id": self.run_id, "attempt": self.attempt,
                "stage_id": stage_id, "node_name": _CURRENT_STAGE_NAME.get() or role,
                "role": role, "provider": provider, "model": model, "method": method,
                "started_at": started_at, "ended_at": iso(), "duration_ms": duration_ms,
                "status": status, "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"],
                "cache_tokens": usage["cache_tokens"], "total_tokens": usage["total_tokens"],
                "cost": cost, "currency": self.price_snapshot.currency, "cost_source": cost_source,
                "upstream_inference_cost": usage["upstream_inference_cost"],
                "resolved_model": usage["resolved_model"], "generation_id": usage["generation_id"],
                "finish_reason": usage["finish_reason"],
                "raw_usage": usage["raw_usage"],
                "error": truncate(error, 500),
            })
            if usage["warning"]:
                self.warn("llm_usage", usage["warning"], {"role": role, "model": model, "stage_id": stage_id})
            if price_warning:
                self.warn("pricing", price_warning, {"role": role, "model": model, "stage_id": stage_id})
            aggregate = self._stages.get(stage_id)
            if aggregate:
                aggregate.llm_call_count += 1
                aggregate.input_tokens += int(usage["input_tokens"] or 0)
                aggregate.output_tokens += int(usage["output_tokens"] or 0)
                aggregate.cache_tokens += int(usage["cache_tokens"] or 0)
                aggregate.total_tokens += int(usage["total_tokens"] or 0)
                aggregate.cost += float(cost)
                aggregate.providers.add(provider)
                aggregate.models.add(model)

    def record_tool_call(self, *, tool_name: str, tool_kind: str, started_at: str, duration_ms: int, status: str, query: str = "", candidate_count: int = 0, page_read_count: int = 0, credits: Any = None, error: str = "", extra: dict[str, Any] | None = None) -> None:
        if not self.enabled:
            return
        with self._lock:
            stage_id = _CURRENT_STAGE_ID.get() or ""
            append_csv(self.tool_csv, TOOL_COLUMNS, {
                "run_id": self.run_id, "attempt": self.attempt, "stage_id": stage_id,
                "tool_name": tool_name, "tool_kind": tool_kind, "started_at": started_at, "ended_at": iso(),
                "duration_ms": duration_ms, "status": status, "query": truncate(query, 300),
                "candidate_count": candidate_count, "page_read_count": page_read_count,
                "credits": credits, "error": truncate(error, 500), "extra_json": extra or {},
            })
            aggregate = self._stages.get(stage_id)
            if aggregate:
                aggregate.tool_call_count += 1
                if tool_kind in {"search", "search_batch"}:
                    aggregate.search_call_count += 1
                aggregate.page_read_count += int(page_read_count or 0)
                aggregate.candidate_count += int(candidate_count or 0)

    def record_event(self, payload: dict[str, Any]) -> None:
        if self.enabled:
            with self._lock:
                append_jsonl(self.events_jsonl, {"run_id": self.run_id, "attempt": self.attempt, "created_at": iso(), **payload})

    def record_page_read(self, payload: dict[str, Any]) -> None:
        if self.enabled:
            with self._lock:
                append_jsonl(self.page_reads_jsonl, {
                    "run_id": self.run_id,
                    "task_id": self._meta.get("task_id", self.run_dir.name),
                    **payload,
                })

    def warn(self, kind: str, message: str, context: dict[str, Any] | None = None) -> None:
        if self.enabled:
            with self._lock:
                append_jsonl(self.warning_jsonl, {"run_id": self.run_id, "attempt": self.attempt, "created_at": iso(), "kind": kind, "message": message, "context": context or {}})

    def compute_totals(self) -> dict[str, Any]:
        llm_call_count = input_tokens = output_tokens = cache_tokens = 0
        total_cost = 0.0
        for item in iter_jsonl(self.llm_jsonl):
            if item.get("run_id") != self.run_id:
                continue
            llm_call_count += 1
            input_tokens += int(item.get("input_tokens") or 0)
            output_tokens += int(item.get("output_tokens") or 0)
            cache_tokens += int(item.get("cache_tokens") or 0)
            total_cost += _to_float(item.get("cost"))
        search_call_count = sum(1 for row in iter_csv(self.tool_csv) if row.get("run_id") == self.run_id and row.get("tool_kind") in {"search", "search_batch"})
        return {"llm_call_count": llm_call_count, "search_call_count": search_call_count, "input_tokens": input_tokens, "output_tokens": output_tokens, "cache_tokens": cache_tokens, "total_cost": total_cost}

    def _outline_round_has_row(self, outline_round: int) -> bool:
        if not self.outline_round_csv.exists():
            return False
        try:
            with self.outline_round_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                return any(
                    row.get("run_id") == self.run_id
                    and int(row.get("outline_round") or -1) == outline_round
                    for row in csv.DictReader(handle)
                )
        except (OSError, ValueError, TypeError):
            return False

    @staticmethod
    def _is_outline_stage_row(row: dict[str, str]) -> bool:
        node_name = str(row.get("node_name", "")).strip()
        stage_kind = str(row.get("stage_kind", "")).strip()
        return (
            node_name == "planner"
            or (node_name == "analyst" and stage_kind == "outline_review")
            or (node_name == "retriever" and stage_kind == "outline_global")
        )

    def _outline_stage_ids_since_cursor(self, current_stage_id: str) -> list[str]:
        cursor = str(self._meta.get("_outline_round_cursor_stage_id", "") or "")
        stage_ids: list[str] = []
        collecting = not cursor
        for row in iter_csv(self.stage_csv):
            if row.get("run_id") != self.run_id:
                continue
            row_stage_id = str(row.get("stage_id", ""))
            if not collecting:
                if row_stage_id == cursor:
                    collecting = True
                continue
            if self._is_outline_stage_row(row):
                stage_ids.append(row_stage_id)
            if row_stage_id == current_stage_id:
                break
        return unique_preserve_order([stage_id for stage_id in stage_ids if stage_id])

    def _outline_llm_usage_for_stages(self, stage_ids: list[str]) -> dict[str, int]:
        selected = set(stage_ids)
        usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        for item in iter_jsonl(self.llm_jsonl):
            if item.get("run_id") != self.run_id or str(item.get("stage_id", "")) not in selected:
                continue
            input_tokens = int(item.get("input_tokens") or 0)
            output_tokens = int(item.get("output_tokens") or 0)
            total_tokens = int(item.get("total_tokens") or 0) or input_tokens + output_tokens
            usage["input_tokens"] += input_tokens
            usage["output_tokens"] += output_tokens
            usage["total_tokens"] += total_tokens
        return usage

    def _outline_tool_count_for_stages(self, stage_ids: list[str]) -> int:
        selected = set(stage_ids)
        return sum(
            1
            for row in iter_csv(self.tool_csv)
            if row.get("run_id") == self.run_id and str(row.get("stage_id", "")) in selected
        )

    @staticmethod
    def _outline_evidence_snapshot(state: dict[str, Any]) -> dict[str, list[str]]:
        snapshot: dict[str, list[str]] = {}
        for node_id, source_ids in (state.get("outline_target_evidence_map", {}) or {}).items():
            normalized_node_id = str(node_id).strip()
            if not normalized_node_id:
                continue
            snapshot[normalized_node_id] = unique_preserve_order(
                [str(source_id).strip() for source_id in source_ids or [] if str(source_id).strip()]
            )
        return snapshot

    @staticmethod
    def _outline_new_evidence_counts(previous: dict[str, Any], current: dict[str, list[str]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for node_id, source_ids in current.items():
            previous_ids = {
                str(source_id).strip()
                for source_id in (previous.get(node_id, []) if isinstance(previous, dict) else [])
                if str(source_id).strip()
            }
            new_ids = [source_id for source_id in source_ids if source_id not in previous_ids]
            if new_ids:
                counts[node_id] = len(unique_preserve_order(new_ids))
        return counts

    def _record_outline_round(self, *, stage_id: str, before: dict[str, Any], after: dict[str, Any]) -> None:
        log = (after.get("run_logs", []) or [])[-1] if after.get("run_logs") else {}
        extra = dict((log.get("extra") or {}) if isinstance(log, dict) and isinstance(log.get("extra"), dict) else {})
        planner_mode = str(extra.get("mode", "")).strip() or ("initialize" if not before.get("outline_nodes") else "update")
        is_full_outline_output = (
            planner_mode == "initialize"
            or str(extra.get("outline_replan", "")).strip() in {"completed", "fallback"}
            or bool(str(extra.get("outline_research_round_completed", "")).strip())
        )
        if not is_full_outline_output:
            return
        try:
            outline_round = max(0, int(after.get("outline_iteration_count", 0) or 0))
        except (TypeError, ValueError):
            outline_round = 0
        if self._outline_round_has_row(outline_round):
            return
        stage_ids = self._outline_stage_ids_since_cursor(stage_id)
        usage = self._outline_llm_usage_for_stages(stage_ids)
        outline_text = str(after.get("research_plan", "") or "").split("## Dynamic Outline Status", 1)[0].strip()
        nodes = [dict(item) for item in (after.get("outline_nodes", []) or []) if isinstance(item, dict)]
        node_ids = [str(item.get("node_id", "")).strip() for item in nodes if str(item.get("node_id", "")).strip()]
        previous_node_ids = {str(item.get("node_id", "")).strip() for item in (before.get("outline_nodes", []) or []) if isinstance(item, dict) and str(item.get("node_id", "")).strip()}
        current_node_ids = set(node_ids)
        leaf_nodes = [item for item in nodes if bool(item.get("is_leaf", True))]
        top_level_count = sum(1 for item in nodes if not str(item.get("parent_id", "")).strip())
        bound_ids = {
            str(source_id).strip()
            for item in leaf_nodes
            for source_id in (item.get("bound_evidence_ids", item.get("evidence_ids", [])) or [])
            if str(source_id).strip()
        }
        after_evidence = {
            str(item.get("source_id", "")).strip()
            for item in (after.get("evidence_registry", []) or [])
            if isinstance(item, dict) and str(item.get("source_id", "")).strip()
        }
        previous_evidence = {
            str(source_id).strip()
            for source_id in (self._meta.get("_outline_round_evidence_ids", []) or [])
            if str(source_id).strip()
        }
        current_query_count = len(after.get("retrieval_queries", []) or [])
        try:
            previous_query_count = max(0, int(self._meta.get("_outline_round_query_count", 0) or 0))
        except (TypeError, ValueError):
            previous_query_count = 0
        analyst_verdict = str(after.get("outline_review_verdict", "") or "").strip()
        termination_reason = str(extra.get("outline_block_reason", "") or "")
        if not termination_reason and str(after.get("outline_refinement_status", "")) == "ready":
            termination_reason = "planner_finalize"
        current_outline_path = str((after.get("outline_history_artifacts", {}) or {}).get("latest_markdown", "") or "")
        append_csv(self.outline_round_csv, OUTLINE_ROUND_COLUMNS, {
            "task_id": self._meta.get("task_id", self.run_dir.name),
            "run_id": self.run_id,
            "timestamp": iso(),
            "outline_round": outline_round,
            "outline_version": int(after.get("outline_version", 1) or 1),
            "planner_mode": planner_mode,
            "planner_action": str(after.get("outline_planner_action", "") or ""),
            "outline_status": str(after.get("outline_refinement_status", "") or ""),
            "leaf_node_count": len(leaf_nodes),
            "top_level_section_count": top_level_count,
            "total_bound_evidence_count": len(bound_ids),
            "new_evidence_count_since_previous_outline": len(after_evidence - previous_evidence),
            "query_count_since_previous_outline": max(0, current_query_count - previous_query_count),
            "analyst_verdict_available": bool(analyst_verdict and analyst_verdict != "pending"),
            "analyst_verdict": analyst_verdict,
            "termination_reason": termination_reason,
            "outline_text_hash": hashlib.sha256(outline_text.encode("utf-8")).hexdigest(),
            "current_outline_path": current_outline_path,
            "evidence_none_node_count": sum(
                1
                for item in leaf_nodes
                if not list(item.get("bound_evidence_ids", item.get("evidence_ids", [])) or [])
            ),
            "node_ids_json": node_ids,
            "added_node_ids_json": [item for item in node_ids if item not in previous_node_ids],
            "removed_node_ids_json": sorted(previous_node_ids - current_node_ids),
            "tool_call_count": self._outline_tool_count_for_stages(stage_ids),
            "input_tokens": usage["input_tokens"],
            "output_tokens": usage["output_tokens"],
            "total_tokens": usage["total_tokens"],
        })
        self._meta["_outline_round_cursor_stage_id"] = stage_id
        self._meta["_outline_round_evidence_ids"] = sorted(after_evidence)
        self._meta["_outline_round_query_count"] = current_query_count
        recorded = dict(self._meta.get("_outline_rounds_recorded", {}) or {})
        recorded[str(outline_round)] = {"stage_id": stage_id, "recorded_at": iso()}
        self._meta["_outline_rounds_recorded"] = recorded
        _write_json(self.meta_path, self._meta)

    def record_stage_events(self, node_name: str, chapter_id: str, stage_id: str, before: dict[str, Any], after: dict[str, Any], *, status: str, error: str = "") -> None:
        draft_version_before = self._latest_draft_version(chapter_id) if chapter_id else 0
        draft_version_after = draft_version_before
        if node_name == "writer" and chapter_id and status == "ok":
            recorded_version = self._record_draft_version(chapter_id, stage_id, after)
            draft_version_after = recorded_version or draft_version_before
        if node_name == "analyst" and chapter_id and status == "ok":
            # A failed Analyst call has no new verdict. Even on a nominally
            # successful stage, only consume Analyst logs added by this stage;
            # never reuse the previous state's last Analyst result.
            self._record_check_event(chapter_id, stage_id, before, after)
        if node_name == "planner":
            self._record_recovery_event(chapter_id, stage_id, before, after, status=status, error=error)
        if node_name in {"writer", "retriever"} and chapter_id:
            self._record_recovery_effect_event(
                node_name,
                chapter_id,
                stage_id,
                before,
                after,
                status=status,
                error=error,
                draft_version_before=draft_version_before,
                draft_version_after=draft_version_after,
            )
        if node_name == "retriever":
            self._record_evidence_funnel(chapter_id, stage_id, after)
        if node_name == "postprocessor":
            self._record_final_citation_funnel(stage_id, after)

    def _record_draft_version(self, chapter_id: str, stage_id: str, state: dict[str, Any]) -> int | None:
        draft = str((state.get("draft_sections", {}) or {}).get(chapter_id, "")).strip()
        if not draft:
            return None
        version_dir = self.root / "draft_versions" / chapter_id
        version = len(list(version_dir.glob("draft_v*.md"))) + 1 if version_dir.exists() else 1
        path = version_dir / f"draft_v{version}.md"
        title = str(((state.get("section_contracts", {}) or {}).get(chapter_id, {}) or {}).get("section_title", chapter_id)).strip()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {title}\n\n{draft}\n", encoding="utf-8")
        self.record_event({"event_type": "draft_version", "stage_id": stage_id, "chapter_id": chapter_id, "version": version, "draft_path": str(path.resolve()), "rewrite_count": int((state.get("node_rewrite_counts", {}) or {}).get(chapter_id, 0) or 0)})
        return version

    def _record_check_event(
        self,
        chapter_id: str,
        stage_id: str,
        before: dict[str, Any],
        state: dict[str, Any],
    ) -> None:
        before_logs = list(before.get("run_logs", []) or [])
        after_logs = list(state.get("run_logs", []) or [])
        new_logs = after_logs[len(before_logs):] if len(after_logs) >= len(before_logs) else []
        logs = [
            log
            for log in new_logs
            if isinstance(log, dict) and log.get("node_name") == "analyst"
        ]
        if not logs:
            return
        extra = dict((logs[-1].get("extra") or {}) if isinstance(logs[-1].get("extra"), dict) else {})
        mode = str(extra.get("mode", "")).strip()
        if mode not in {"prewrite", "postwrite", "outline_review"}:
            return
        contract = dict(((state.get("section_contracts", {}) or {}).get(chapter_id, {}) or {}))
        event = {
            "event_type": "check", "stage_id": stage_id, "chapter_id": chapter_id,
            "check_type": mode, "verdict": extra.get("prewrite_verdict") or extra.get("verdict") or contract.get("postwrite_verdict", ""),
            "failure_type": extra.get("failure_type") or contract.get("postwrite_failure_type", ""),
            "failure_source": self._postwrite_failure_source(extra=extra, mode=mode, verdict=extra.get("verdict") or contract.get("postwrite_verdict", "")),
            "triggered_baseline_retrieval": bool(contract.get("prewrite_needs_baseline_retrieval", False)),
            "triggered_rewrite": str(contract.get("recovery_action", "")) == "rewrite",
            "baseline_retrieval_count": int((state.get("node_baseline_retrieval_counts", {}) or {}).get(chapter_id, 0) or 0),
            "targeted_retrieval_count": int((state.get("node_targeted_retrieval_counts", {}) or {}).get(chapter_id, 0) or 0),
            "rewrite_count": int((state.get("node_rewrite_counts", {}) or {}).get(chapter_id, 0) or 0),
            "recovery_action": contract.get("recovery_action", ""),
            "blocked": str((state.get("node_status", {}) or {}).get(chapter_id, "")) == "needs_deepen",
            "note": contract.get("postwrite_note") or (state.get("node_review_notes", {}) or {}).get(chapter_id, ""),
        }
        if mode == "postwrite":
            review_dir = self.root / "draft_versions" / chapter_id
            review_version = len(list(review_dir.glob("review_v*.json"))) + 1 if review_dir.exists() else 1
            review_path = review_dir / f"review_v{review_version}.json"
            _write_json(review_path, event)
            event["review_path"] = str(review_path.resolve())
            event["review_version"] = review_version
        self.record_event(event)

    @staticmethod
    def _postwrite_failure_source(*, extra: dict[str, Any], mode: str, verdict: Any) -> str:
        if mode != "postwrite" or str(verdict).strip().lower() not in {"fail", "invalid"}:
            return "none"
        source = str(extra.get("failure_source", "")).strip()
        if source in {"draft_quality", "analyst_empty_output", "analyst_format_error", "tool_error"}:
            return source
        return "unknown"

    def _latest_postwrite_failure_source(self, chapter_id: str) -> str:
        for event in reversed(list(iter_jsonl(self.events_jsonl))):
            if event.get("run_id") != self.run_id:
                continue
            if event.get("event_type") != "check" or event.get("check_type") != "postwrite":
                continue
            if str(event.get("chapter_id", "")) != chapter_id:
                continue
            if str(event.get("verdict", "")).strip().lower() not in {"fail", "invalid"}:
                continue
            source = str(event.get("failure_source", "")).strip()
            return source if source in {"draft_quality", "analyst_empty_output", "analyst_format_error", "tool_error"} else "unknown"
        return "unknown"

    def _recovery_id(self, chapter_id: str, recovery_action: str, state: dict[str, Any]) -> str:
        rewrite_count = int((state.get("node_rewrite_counts", {}) or {}).get(chapter_id, 0) or 0)
        targeted_count = int((state.get("node_targeted_retrieval_counts", {}) or {}).get(chapter_id, 0) or 0)
        parts = [self.run_id, chapter_id, recovery_action, str(rewrite_count), str(targeted_count)]
        return ":".join(parts)

    def _latest_draft_version(self, chapter_id: str) -> int:
        version_dir = self.root / "draft_versions" / chapter_id
        if not version_dir.exists():
            return 0
        return len(list(version_dir.glob("draft_v*.md")))

    @staticmethod
    def _draft_text(state: dict[str, Any], chapter_id: str) -> str:
        return str((state.get("draft_sections", {}) or {}).get(chapter_id, "")).strip()

    @staticmethod
    def _new_node_evidence_count(before: dict[str, Any], after: dict[str, Any], chapter_id: str) -> int:
        before_ids = {
            str(source_id).strip()
            for source_id in (before.get("node_evidence_map", {}) or {}).get(chapter_id, [])
            if str(source_id).strip()
        }
        after_ids = unique_preserve_order(
            [
                str(source_id).strip()
                for source_id in (after.get("node_evidence_map", {}) or {}).get(chapter_id, [])
                if str(source_id).strip()
            ]
        )
        return sum(1 for source_id in after_ids if source_id not in before_ids)

    def _search_call_count_for_stage(self, stage_id: str) -> int:
        return sum(
            1
            for row in iter_csv(self.tool_csv)
            if str(row.get("stage_id", "")) == stage_id and row.get("tool_kind") in {"search", "search_batch"}
        )

    def _recovery_delta_fields(
        self,
        chapter_id: str,
        stage_id: str,
        before: dict[str, Any],
        after: dict[str, Any],
        *,
        draft_version_before: int | None = None,
        draft_version_after: int | None = None,
    ) -> dict[str, Any]:
        before_version = self._latest_draft_version(chapter_id) if draft_version_before is None else draft_version_before
        after_version = before_version if draft_version_after is None else draft_version_after
        before_draft = self._draft_text(before, chapter_id)
        after_draft = self._draft_text(after, chapter_id)
        return {
            "draft_version_before": before_version,
            "draft_version_after": after_version,
            "draft_changed": bool(before_draft != after_draft),
            "actual_new_evidence_count": self._new_node_evidence_count(before, after, chapter_id),
            "actual_search_call_count": self._search_call_count_for_stage(stage_id),
        }

    def _record_recovery_event(self, chapter_id: str, stage_id: str, before: dict[str, Any], state: dict[str, Any], *, status: str, error: str) -> None:
        log = (state.get("run_logs", []) or [])[-1] if state.get("run_logs") else {}
        extra = dict((log.get("extra") or {}) if isinstance(log, dict) and isinstance(log.get("extra"), dict) else {})
        if not {"recovery_action", "rewrite_node", "targeted_retrieval_node", "postwrite_blocked", "evidence_limited_node"}.intersection(extra):
            return
        target = str(extra.get("rewrite_node") or extra.get("targeted_retrieval_node") or extra.get("postwrite_blocked") or extra.get("evidence_limited_node") or chapter_id)
        recovery_action = str(extra.get("recovery_action", ""))
        self.record_event({
            "event_type": "recovery", "recovery_phase": "decision", "stage_id": stage_id, "chapter_id": target,
            "recovery_id": self._recovery_id(target, recovery_action, state),
            "recovery_action": recovery_action, "failure_type": extra.get("failure_type", ""),
            "failure_source": self._latest_postwrite_failure_source(target),
            "baseline_retrieval_attempts": extra.get("baseline_retrieval_attempts", ""), "no_admission_rounds": extra.get("no_admission_rounds", ""),
            "rewrite_count": int((state.get("node_rewrite_counts", {}) or {}).get(target, 0) or 0),
            "targeted_retrieval_count": int((state.get("node_targeted_retrieval_counts", {}) or {}).get(target, 0) or 0),
            "result_status": status, "blocked": bool(extra.get("postwrite_blocked")), "error": truncate(error, 500),
            **self._recovery_delta_fields(target, stage_id, before, state),
        })

    def _record_recovery_effect_event(
        self,
        node_name: str,
        chapter_id: str,
        stage_id: str,
        before: dict[str, Any],
        after: dict[str, Any],
        *,
        status: str,
        error: str,
        draft_version_before: int,
        draft_version_after: int,
    ) -> None:
        before_contract = dict(((before.get("section_contracts", {}) or {}).get(chapter_id, {}) or {}))
        action = str(before_contract.get("recovery_action", "")).strip().lower()
        if node_name == "writer" and action not in {"rewrite", "targeted_retrieval"}:
            return
        if node_name == "retriever" and action != "targeted_retrieval":
            return
        self.record_event({
            "event_type": "recovery",
            "recovery_phase": "effect",
            "effect_stage": node_name,
            "stage_id": stage_id,
            "chapter_id": chapter_id,
            "recovery_id": self._recovery_id(chapter_id, action, after),
            "recovery_action": action,
            "failure_type": before_contract.get("postwrite_failure_type", ""),
            "failure_source": self._latest_postwrite_failure_source(chapter_id),
            "rewrite_count": int((after.get("node_rewrite_counts", {}) or {}).get(chapter_id, 0) or 0),
            "targeted_retrieval_count": int((after.get("node_targeted_retrieval_counts", {}) or {}).get(chapter_id, 0) or 0),
            "result_status": status,
            "blocked": str((after.get("node_status", {}) or {}).get(chapter_id, "")) == "needs_deepen",
            "error": truncate(error, 500),
            **self._recovery_delta_fields(
                chapter_id,
                stage_id,
                before,
                after,
                draft_version_before=draft_version_before,
                draft_version_after=draft_version_after,
            ),
        })

    def _record_evidence_funnel(self, chapter_id: str, stage_id: str, state: dict[str, Any]) -> None:
        diagnostic = latest_retrieval_diagnostic(state, chapter_id)
        if not diagnostic:
            return
        final_admitted_ids = [str(item.get("candidate_id", "")) for item in diagnostic.get("final_admission", []) if isinstance(item, dict) and item.get("admit")]
        self.record_event({
            "event_type": "evidence_funnel", "stage_id": stage_id,
            "chapter_id": chapter_id or str(diagnostic.get("node_id", "")), "retrieval_mode": diagnostic.get("retrieval_mode", ""),
            "candidate_ids": [item.get("candidate_id") for item in diagnostic.get("candidate_records", []) if isinstance(item, dict)],
            "admitted_candidate_ids": diagnostic.get("admitted_candidate_ids") or diagnostic.get("selected_candidate_ids") or final_admitted_ids,
            "hydrated_candidate_ids": [item.get("candidate_id") for item in diagnostic.get("hydrated_candidates", []) if isinstance(item, dict) and item.get("status") == "hydrated"],
            "bound_evidence_ids": list((state.get("node_evidence_map", {}) or {}).get(chapter_id, [])) if chapter_id and chapter_id != "GLOBAL" else list(state.get("global_seed_evidence_ids", []) or []),
            "cited_evidence_ids": list((state.get("node_used_evidence_ids", {}) or {}).get(chapter_id, [])) if chapter_id and chapter_id != "GLOBAL" else [],
            "candidate_count": len(diagnostic.get("candidate_records", []) or []),
            "admitted_count": len(diagnostic.get("admitted_candidate_ids") or diagnostic.get("selected_candidate_ids") or final_admitted_ids),
            "hydrated_count": len([item for item in diagnostic.get("hydrated_candidates", []) if isinstance(item, dict) and item.get("status") == "hydrated"]),
            "query_count": int(diagnostic.get("query_count", 0) or 0),
            "raw_url_count": int(diagnostic.get("raw_url_count", 0) or 0),
            "unique_candidate_count": int(diagnostic.get("unique_candidate_count", 0) or 0),
            "selected_url_count": int(diagnostic.get("selected_url_count", 0) or 0),
            "reader_success_count": int(diagnostic.get("reader_success_count", 0) or 0),
            "admitted_source_count": int(diagnostic.get("admitted_source_count", 0) or 0),
            "evidence_excerpt_count": int(diagnostic.get("evidence_excerpt_count", 0) or 0),
            "source_yield": float(diagnostic.get("source_yield", 0.0) or 0.0),
            "selecturl_precision": float(diagnostic.get("selecturl_precision", 0.0) or 0.0),
            "reader_precision": float(diagnostic.get("reader_precision", 0.0) or 0.0),
            "evidence_density": float(diagnostic.get("evidence_density", 0.0) or 0.0),
            "bound_count": len((state.get("node_evidence_map", {}) or {}).get(chapter_id, [])) if chapter_id and chapter_id != "GLOBAL" else len(state.get("global_seed_evidence_ids", []) or []),
            "cited_count": len((state.get("node_used_evidence_ids", {}) or {}).get(chapter_id, [])) if chapter_id and chapter_id != "GLOBAL" else 0,
        })

    def _record_final_citation_funnel(self, stage_id: str, state: dict[str, Any]) -> None:
        for chapter_id, bound in (state.get("node_evidence_map", {}) or {}).items():
            cited = list((state.get("node_used_evidence_ids", {}) or {}).get(chapter_id, []))
            self.record_event({"event_type": "final_chapter_citations", "stage_id": stage_id, "chapter_id": chapter_id, "bound_evidence_ids": list(bound), "cited_evidence_ids": cited, "bound_count": len(bound), "cited_count": len(cited)})

class InstrumentedToolRegistry:
    def __init__(self, delegate: Any, recorder: ExperimentRecorder):
        self._delegate = delegate
        self._recorder = recorder
        self.verbose_console = getattr(delegate, "verbose_console", False)

    def register(self, name: str, tool: object) -> None:
        return self._delegate.register(name, tool)

    def get(self, name: str) -> object:
        return self._delegate.get(name)

    def list_tool_specs(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        return self._delegate.list_tool_specs(names)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        args = dict(arguments or {})
        started_at = iso()
        start_perf = time.perf_counter()
        try:
            result = self._delegate.call_tool(name, args)
        except Exception as exc:
            self._recorder.record_tool_call(tool_name=name, tool_kind=tool_kind(name), started_at=started_at, duration_ms=int((time.perf_counter() - start_perf) * 1000), status="error", query=str(args.get("query") or args.get("target_url") or ""), error=str(exc))
            raise
        self._recorder.record_tool_call(tool_name=name, tool_kind=tool_kind(name), started_at=started_at, duration_ms=int((time.perf_counter() - start_perf) * 1000), status="ok", query=str(args.get("query") or args.get("target_url") or ""), candidate_count=candidate_count(result), page_read_count=1 if tool_kind(name) == "page_read" else 0, credits=extract_credits(result))
        return result

    def search(self, queries: list[str], **kwargs: Any) -> Any:
        started_at = iso()
        start_perf = time.perf_counter()
        return_usage = bool(kwargs.get("return_usage", False))
        kwargs["return_usage"] = True
        try:
            results, usage = self._delegate.search(queries, **kwargs)
        except Exception as exc:
            self._recorder.record_tool_call(tool_name="tool_registry.search", tool_kind="search_batch", started_at=started_at, duration_ms=int((time.perf_counter() - start_perf) * 1000), status="error", query=" | ".join(str(q) for q in queries[:3]), error=str(exc))
            raise
        self._recorder.record_tool_call(tool_name="tool_registry.search", tool_kind="search_batch", started_at=started_at, duration_ms=int((time.perf_counter() - start_perf) * 1000), status="ok", query=" | ".join(str(q) for q in queries[:3]), candidate_count=len(results or []), extra={"usage": usage})
        return (results, usage) if return_usage else results

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


def current_stage_id() -> str:
    return _CURRENT_STAGE_ID.get() or ""


def _git_commit(run_dir: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(run_dir if (run_dir / ".git").exists() else Path.cwd()),
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""

def _parse_iso(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def _current_chapter_id(state: dict[str, Any]) -> str:
    node_id = str(state.get("current_node_id") or "").strip()
    if node_id:
        return node_id
    return "GLOBAL" if str(state.get("current_retrieval_mode", "")) == "outline_global" else ""


def _stage_kind(node_name: str, state: dict[str, Any]) -> str:
    if node_name == "retriever":
        return str(state.get("current_retrieval_mode", "baseline"))
    if node_name == "analyst":
        if not bool(state.get("outline_ready", False)):
            return "outline_review"
        current = str(state.get("current_node_id") or "")
        contract = dict(((state.get("section_contracts", {}) or {}).get(current, {}) or {}))
        has_brief = bool(str(contract.get("section_brief", "")).strip())
        has_draft = bool(str((state.get("draft_sections", {}) or {}).get(current, "")).strip())
        return "postwrite" if current and has_draft and has_brief else "prewrite"
    if node_name == "writer":
        current = str(state.get("current_node_id") or "")
        rewrite_count = int((state.get("node_rewrite_counts", {}) or {}).get(current, 0) or 0)
        return "rewrite" if rewrite_count > 0 and current in (state.get("draft_sections", {}) or {}) else "initial"
    return node_name


def latest_retrieval_diagnostic(state: dict[str, Any], chapter_id: str) -> dict[str, Any]:
    diagnostics = [item for item in state.get("retrieval_diagnostics", []) or [] if isinstance(item, dict)]
    if not diagnostics:
        return {}
    if chapter_id and chapter_id != "GLOBAL":
        for item in reversed(diagnostics):
            if str(item.get("node_id", "")) == chapter_id or str(item.get("node_label", "")) == chapter_id:
                return dict(item)
    if chapter_id == "GLOBAL":
        for item in reversed(diagnostics):
            if str(item.get("retrieval_mode", "")) == "outline_global":
                return dict(item)
    return dict(diagnostics[-1])


def _stage_evidence_counts(chapter_id: str, state: dict[str, Any]) -> dict[str, int]:
    diagnostic = latest_retrieval_diagnostic(state, chapter_id)
    candidate_n = len(diagnostic.get("candidate_records", []) or []) if diagnostic else 0
    admitted_n = len(diagnostic.get("admitted_candidate_ids") or diagnostic.get("selected_candidate_ids") or []) if diagnostic else 0
    hydrated_n = len([item for item in diagnostic.get("hydrated_candidates", []) if isinstance(item, dict) and item.get("status") == "hydrated"]) if diagnostic else 0
    bound_n = len((state.get("node_evidence_map", {}) or {}).get(chapter_id, [])) if chapter_id and chapter_id != "GLOBAL" else len(state.get("global_seed_evidence_ids", []) or [])
    cited_n = len((state.get("node_used_evidence_ids", {}) or {}).get(chapter_id, [])) if chapter_id and chapter_id != "GLOBAL" else 0
    return {"evidence_candidate_count": candidate_n, "evidence_admitted_count": admitted_n, "evidence_hydrated_count": hydrated_n, "evidence_bound_count": bound_n, "evidence_cited_count": cited_n}


def tool_kind(name: str) -> str:
    lowered = name.lower()
    if "extract" in lowered or "read_url" in lowered or "reader" in lowered:
        return "page_read"
    if "search" in lowered or lowered in {"pubmed", "web_search", "scholarly_search"}:
        return "search"
    return "tool"


def candidate_count(result: Any) -> int:
    if isinstance(result, list):
        return len(result)
    if isinstance(result, dict):
        if isinstance(result.get("results"), list):
            return len(result["results"])
        return 1 if result else 0
    return 0


def extract_credits(result: Any) -> Any:
    if isinstance(result, dict):
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else result
        for key in ("credits", "credit", "credits_used", "api_credits"):
            if isinstance(usage, dict) and key in usage:
                return usage.get(key)
    return None


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            if isinstance(payload, dict):
                yield payload


def iter_csv(path: Path) -> Iterator[dict[str, str]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)

class InstrumentedLLMService:
    def __init__(self, delegate: Any, recorder: ExperimentRecorder, config: Any):
        self._delegate = delegate
        self._recorder = recorder
        self._config = config

    def complete(self, role: str, system_prompt: str, user_prompt: str) -> str:
        return self._recorded_call("complete", role, lambda: self._delegate.complete(role, system_prompt, user_prompt))

    def complete_json(self, role: str, system_prompt: str, user_prompt: str) -> str:
        return self._recorded_call("complete_json", role, lambda: self._delegate.complete_json(role, system_prompt, user_prompt))

    def complete_with_tools(self, role: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        return self._recorded_call("complete_with_tools", role, lambda: self._delegate.complete_with_tools(role, messages, tools))

    def _recorded_call(self, method: str, role: str, operation: Any) -> Any:
        settings = self._config.resolve_role(role)
        started_at = iso()
        start_perf = time.perf_counter()
        try:
            result = operation()
        except Exception as exc:
            self._recorder.record_llm_call(
                role=role, provider=settings.provider, model=settings.model, method=method,
                started_at=started_at, duration_ms=int((time.perf_counter() - start_perf) * 1000),
                status="error", raw_usage=getattr(self._delegate, "last_call_usage", None), error=str(exc),
            )
            raise
        self._recorder.record_llm_call(
            role=role, provider=settings.provider, model=settings.model, method=method,
            started_at=started_at, duration_ms=int((time.perf_counter() - start_perf) * 1000),
            status="ok", raw_usage=getattr(self._delegate, "last_call_usage", None),
        )
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)

def classify_final_status(state: dict[str, Any] | None, *, exception: BaseException | None = None) -> str:
    if exception is not None:
        return "exception_failed"
    state = state or {}
    if str(state.get("outline_refinement_status", "")).strip().lower() == "blocked":
        return "actively_blocked"
    leaf_ids = [str(node.get("node_id", "")) for node in state.get("outline_nodes", []) if bool(node.get("is_leaf", True))]
    locked = set(str(item) for item in state.get("locked_node_ids", []) or [])
    blocked = set(str(item) for item in state.get("blocked_node_ids", []) or [])
    terminal = locked | blocked
    final_report = str((state.get("final_report_artifacts", {}) or {}).get("final_report", "")).strip()
    if leaf_ids and set(leaf_ids).issubset(terminal) and final_report:
        return "normal_completed"
    if any(str((log.get("extra") or {}).get("postwrite_blocked", "")).strip() for log in state.get("run_logs", []) if isinstance(log, dict)):
        return "actively_blocked"
    if final_report or state.get("draft_sections"):
        return "partial_completed"
    return "partial_completed"
