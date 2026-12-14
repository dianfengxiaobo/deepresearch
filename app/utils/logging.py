from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def build_node_log(
    *,
    node_name: str,
    started_at: datetime,
    input_summary: str,
    output_summary: str,
    status: str = "ok",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    duration_ms = int((datetime.now(timezone.utc) - started_at).total_seconds() * 1000)
    payload: dict[str, Any] = {
        "node_name": node_name,
        "started_at": started_at.replace(microsecond=0).isoformat(),
        "duration_ms": duration_ms,
        "input_summary": input_summary,
        "output_summary": output_summary,
        "status": status,
    }
    if extra:
        payload["extra"] = extra
    return payload


def truncate(text: str, limit: int = 220) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 3]}..."
