from __future__ import annotations

from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, Field

from app.utils.ids import make_source_id
from app.utils.logging import utc_now_iso


class EvidenceItem(BaseModel):
    source_id: str
    title: str
    url: str
    source_type: str
    snippet: str = ""
    access_time: str
    locator: str | None = None
    confidence: float = 0.5
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceRegistry:
    def __init__(self, entries: Iterable[EvidenceItem | Mapping[str, Any]] | None = None):
        self._entries: list[EvidenceItem] = []
        self._by_url: dict[str, EvidenceItem] = {}
        for entry in entries or []:
            item = entry if isinstance(entry, EvidenceItem) else EvidenceItem.model_validate(entry)
            self._entries.append(item)
            self._by_url[self._normalize_url(item.url)] = item

    @staticmethod
    def _normalize_url(url: str) -> str:
        raw_url = str(url).strip()
        if not raw_url:
            raise ValueError("Evidence URL must not be empty.")

        parsed = urlsplit(raw_url)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Evidence URL must be an absolute HTTP(S) URL.")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("Evidence URL must not contain user credentials.")

        hostname = parsed.hostname.lower()
        host = f"[{hostname}]" if ":" in hostname else hostname
        port = parsed.port
        if port is not None and not (
            (scheme == "http" and port == 80)
            or (scheme == "https" and port == 443)
        ):
            host = f"{host}:{port}"

        path = parsed.path
        if path == "/":
            path = ""
        elif path:
            path = path.rstrip("/")

        return urlunsplit((scheme, host, path, parsed.query, ""))

    def register(
        self,
        *,
        title: str,
        url: str,
        source_type: str,
        snippet: str = "",
        locator: str | None = None,
        confidence: float = 0.5,
        raw_metadata: dict[str, Any] | None = None,
    ) -> EvidenceItem:
        normalized_url = self._normalize_url(url)
        existing = self._by_url.get(normalized_url)
        if existing:
            if snippet:
                snippet_parts = [
                    str(item).strip()
                    for item in [existing.snippet, snippet]
                    if str(item).strip()
                ]
                existing.snippet = "\n".join(dict.fromkeys(snippet_parts))
            existing.confidence = max(existing.confidence, confidence)
            if locator and not existing.locator:
                existing.locator = locator
            if raw_metadata:
                incoming = dict(raw_metadata)
                list_metadata_keys = (
                    "outline_target_section_ids",
                    "outline_target_node_ids",
                    "outline_target_titles",
                )
                merged_list_metadata: dict[str, list[str]] = {}
                for key in list_metadata_keys:
                    existing_values = [
                        str(item).strip()
                        for item in existing.raw_metadata.get(key, [])
                        if str(item).strip()
                    ]
                    incoming_values = [
                        str(item).strip()
                        for item in incoming.pop(key, [])
                        if str(item).strip()
                    ]
                    values = list(dict.fromkeys(existing_values + incoming_values))
                    if values:
                        merged_list_metadata[key] = values
                existing_hits = [
                    dict(item)
                    for item in existing.raw_metadata.get("retrieval_hits", [])
                    if isinstance(item, dict)
                ]
                incoming_hits = [
                    dict(item)
                    for item in incoming.pop("retrieval_hits", [])
                    if isinstance(item, dict)
                ]
                for hit in incoming_hits:
                    if hit not in existing_hits:
                        existing_hits.append(hit)
                incoming.pop("retrieval_hit_count", None)

                existing_evidence = [
                    str(item).strip()
                    for item in existing.raw_metadata.get("evidence", [])
                    if str(item).strip()
                ]
                incoming_evidence = [
                    str(item).strip()
                    for item in incoming.pop("evidence", [])
                    if str(item).strip()
                ]
                merged_evidence = list(dict.fromkeys(existing_evidence + incoming_evidence))

                existing_summaries = [
                    str(item).strip()
                    for item in existing.raw_metadata.get("summaries", [])
                    if str(item).strip()
                ]
                existing_summary = str(existing.raw_metadata.get("summary", "")).strip()
                if existing_summary and existing_summary not in existing_summaries:
                    existing_summaries.append(existing_summary)
                incoming_summary = str(incoming.get("summary", "")).strip()
                if incoming_summary and incoming_summary not in existing_summaries:
                    existing_summaries.append(incoming_summary)

                existing_distillations = [
                    dict(item)
                    for item in existing.raw_metadata.get("reader_distillations", [])
                    if isinstance(item, dict)
                ]
                existing_distillation = existing.raw_metadata.get("reader_distillation")
                if isinstance(existing_distillation, dict) and existing_distillation not in existing_distillations:
                    existing_distillations.append(dict(existing_distillation))
                incoming_distillation = incoming.get("reader_distillation")
                if isinstance(incoming_distillation, dict) and incoming_distillation not in existing_distillations:
                    existing_distillations.append(dict(incoming_distillation))

                existing.raw_metadata.update(incoming)
                existing.raw_metadata.update(merged_list_metadata)
                if merged_evidence:
                    existing.raw_metadata["evidence"] = merged_evidence
                if existing_summaries:
                    existing.raw_metadata["summaries"] = existing_summaries
                    existing.raw_metadata["summary"] = "\n".join(existing_summaries)
                if existing_distillations:
                    existing.raw_metadata["reader_distillations"] = existing_distillations
                if existing_hits:
                    existing.raw_metadata["retrieval_hits"] = existing_hits
                    existing.raw_metadata["retrieval_hit_count"] = len(existing_hits)
            return existing

        metadata = dict(raw_metadata or {})
        retrieval_hits = [
            dict(item)
            for item in metadata.get("retrieval_hits", [])
            if isinstance(item, dict)
        ]
        if retrieval_hits:
            metadata["retrieval_hits"] = retrieval_hits
            metadata["retrieval_hit_count"] = len(retrieval_hits)
        item = EvidenceItem(
            source_id=make_source_id(len(self._entries) + 1),
            title=title,
            url=url,
            source_type=source_type,
            snippet=snippet,
            access_time=utc_now_iso(),
            locator=locator,
            confidence=confidence,
            raw_metadata=metadata,
        )
        self._entries.append(item)
        self._by_url[normalized_url] = item
        return item

    def register_results(self, results: Iterable[Mapping[str, Any]]) -> list[EvidenceItem]:
        registered: list[EvidenceItem] = []
        for result in results:
            registered.append(
                self.register(
                    title=str(result.get("title", "Untitled source")),
                    url=str(result.get("url", "")),
                    source_type=str(result.get("source_type", "web")),
                    snippet=str(result.get("snippet", "")),
                    locator=result.get("locator"),
                    confidence=float(result.get("confidence", 0.5)),
                    raw_metadata=dict(result.get("raw_metadata", {})),
                )
            )
        return registered

    def to_state(self) -> list[dict[str, Any]]:
        return [entry.model_dump() for entry in self._entries]

    def to_cards(self, source_ids: list[str] | None = None) -> list[dict[str, Any]]:
        allowed = set(source_ids or [])
        cards: list[dict[str, Any]] = []
        for entry in self._entries:
            if allowed and entry.source_id not in allowed:
                continue
            cards.append(
                {
                    "source_id": entry.source_id,
                    "title": entry.title,
                    "source_type": entry.source_type,
                    "snippet": entry.snippet,
                    "locator": entry.locator,
                    "confidence": entry.confidence,
                }
            )
        return cards

    def source_ids(self) -> set[str]:
        return {entry.source_id for entry in self._entries}

    def __len__(self) -> int:
        return len(self._entries)
