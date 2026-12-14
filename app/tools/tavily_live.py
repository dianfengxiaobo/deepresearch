from __future__ import annotations

import re
import time
from typing import Any

import requests

from app.tools.base import BaseTool, ToolResult
from app.utils.logging import truncate


TAVILY_MAX_QUERY_CHARS = 400


class TavilySearchTool(BaseTool):
    name = "tavily_search"
    description = (
        "General web search powered by Tavily for official websites, institutions, news, guides, "
        "policies, and broad web pages. Do not treat this as a biomedical literature database tool."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query for general web content.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results to return (1-10).",
                "default": 5,
                "minimum": 1,
                "maximum": 10,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    api_url = "https://api.tavily.com/search"

    def __init__(self, *, api_key: str | None = None, timeout: int = 30, verbose_console: bool = False):
        self.api_key = api_key
        self.timeout = timeout
        self.verbose_console = verbose_console

    def run(self, query: str, limit: int = 5) -> list[ToolResult]:
        normalized_query = str(query).strip()
        if not normalized_query:
            return []
        safe_limit = max(1, min(int(limit), 10))
        effective_query = self._limit_query(normalized_query)
        payload = self._search_json(effective_query, limit=safe_limit)
        raw_results = payload.get("results", []) if isinstance(payload, dict) else []
        results: list[ToolResult] = []
        for rank, item in enumerate(raw_results[:safe_limit], start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "")).strip() or f"{normalized_query} result"
            url = str(item.get("url", "")).strip() or self.api_url
            content = str(item.get("content", "") or item.get("snippet", "")).strip()
            score = item.get("score", 0.0)
            try:
                confidence = max(0.0, min(1.0, float(score)))
            except (TypeError, ValueError):
                confidence = 0.62
            if confidence <= 0:
                confidence = 0.62
            results.append(
                ToolResult(
                    title=title,
                    url=url,
                    source_type="web",
                    snippet=content or f"General web search hit for '{normalized_query}'.",
                    confidence=confidence,
                    raw_metadata={
                        "query": normalized_query,
                        "effective_query": effective_query,
                        "provider": "tavily",
                        "rank": rank,
                        "score": score,
                    },
                )
            )
        return results

    @staticmethod
    def _limit_query(query: str, max_chars: int = TAVILY_MAX_QUERY_CHARS) -> str:
        normalized = " ".join(str(query).split()).strip()
        if len(normalized) <= max_chars:
            return normalized
        trimmed = normalized[:max_chars].rstrip()
        last_space = trimmed.rfind(" ")
        if last_space >= max_chars // 2:
            trimmed = trimmed[:last_space].rstrip()
        return trimmed or normalized[:max_chars]

    def _search_json(self, query: str, *, limit: int) -> dict[str, Any]:
        key = str(self.api_key or "").strip()
        if not key:
            raise RuntimeError("tavily_search requires TAVILY_API_KEY.")
        headers = {
            "User-Agent": "multi-agent-deep-research/0.1",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        }
        payload = {
            "api_key": key,
            "query": query,
            "search_depth": "basic",
            "max_results": max(1, min(int(limit), 10)),
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        }
        if self.verbose_console:
            print(
                f"[TOOL] tavily_search query={truncate(query, 80)!r} limit={limit} auth=yes key={self._key_summary()}",
                flush=True,
            )
        response = None
        last_error: requests.RequestException | None = None
        for attempt in range(2):
            try:
                response = requests.post(self.api_url, headers=headers, json=payload, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                reason = truncate(str(exc), 240)
                raise RuntimeError(
                    "tavily_search failed due to a network error: "
                    + " | ".join([f"url={self.api_url}", f"key={self._key_summary()}", f"reason={reason}"])
                ) from exc
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    time.sleep(0.4)
                    continue
            break
        if response is None:
            raise RuntimeError("tavily_search failed without a response.") from last_error
        if response.status_code >= 400:
            body = self._safe_error_body(response)
            if self.verbose_console:
                print(
                    f"[TOOL-ERROR] tavily_search status={response.status_code} key={self._key_summary()} body={truncate(body, 240)!r}",
                    flush=True,
                )
            raise RuntimeError(
                "tavily_search failed with HTTP error: "
                + " | ".join(
                    [
                        f"status={response.status_code}",
                        f"url={self.api_url}",
                        f"key={self._key_summary()}",
                        f"body={truncate(body or '<empty>', 500)}",
                    ]
                )
            )
        try:
            payload_json = response.json()
        except ValueError as exc:
            raise RuntimeError("tavily_search returned invalid JSON.") from exc
        return payload_json if isinstance(payload_json, dict) else {}

    @staticmethod
    def _safe_error_body(response: requests.Response) -> str:
        try:
            return response.text or ""
        except Exception:
            return ""

    def _key_summary(self) -> str:
        return "configured=yes" if str(self.api_key or "").strip() else "configured=no"



class TavilyExtractTool(BaseTool):
    name = "tavily_extract_url"
    description = "Internal URL reader for hydration of shortlisted Tavily web candidates."
    input_schema = {
        "type": "object",
        "properties": {
            "target_url": {
                "type": "string",
                "description": "Absolute HTTP(S) URL to extract via Tavily Extract.",
            },
            "max_chars": {
                "type": "integer",
                "description": "Maximum preview characters returned from page text.",
                "default": 24000,
                "minimum": 200,
                "maximum": 24000,
            },
            "query": {
                "type": "string",
                "description": "Optional section-specific query used to return relevant text chunks instead of a noisy full page.",
            },
            "chunks_per_source": {
                "type": "integer",
                "description": "Relevant chunks to return when query is provided (1-5).",
                "default": 5,
                "minimum": 1,
                "maximum": 5,
            },
            "extract_depth": {
                "type": "string",
                "description": "Tavily extraction depth selected upstream by SelectURL.",
                "enum": ["basic", "advanced"],
                "default": "basic",
            },
        },
        "required": ["target_url"],
        "additionalProperties": False,
    }
    api_url = "https://api.tavily.com/extract"

    def __init__(self, *, api_key: str | None = None, timeout: int = 30, verbose_console: bool = False):
        self.api_key = api_key
        self.timeout = timeout
        self.verbose_console = verbose_console

    def run(
        self,
        target_url: str,
        max_chars: int = 24000,
        query: str | None = None,
        chunks_per_source: int = 5,
        extract_depth: str = "basic",
    ) -> dict[str, str | int]:
        normalized_target_url = str(target_url).strip()
        if not normalized_target_url:
            raise ValueError("target_url is required for tavily_extract_url.")
        lowered_url = normalized_target_url.lower()
        if not (lowered_url.startswith("http://") or lowered_url.startswith("https://")):
            raise ValueError("target_url must be an absolute http/https URL.")
        if lowered_url.endswith(".pdf"):
            raise RuntimeError("tavily_extract_url does not support PDF URLs in this hydration phase.")

        key = str(self.api_key or "").strip()
        if not key:
            raise RuntimeError("tavily_extract_url requires TAVILY_API_KEY.")

        safe_max_chars = max(200, min(int(max_chars), 24000))
        normalized_query = str(query or "").strip()
        safe_chunks = max(1, min(int(chunks_per_source), 5))
        normalized_depth = str(extract_depth or "basic").strip().lower()
        if normalized_depth not in {"basic", "advanced"}:
            raise ValueError("extract_depth must be 'basic' or 'advanced'.")
        payload = self._extract_json(
            normalized_target_url,
            query=normalized_query or None,
            chunks_per_source=safe_chunks,
            extract_depth=normalized_depth,
        )
        raw_results = payload.get("results", []) if isinstance(payload, dict) else []
        result = raw_results[0] if raw_results and isinstance(raw_results[0], dict) else {}
        text = str(result.get("raw_content", "") or result.get("content", "") or "")
        cleaned_text = self._clean_extracted_text(text)
        text_preview = truncate(cleaned_text, safe_max_chars)
        if not text_preview:
            failed_results = payload.get("failed_results", []) if isinstance(payload, dict) else []
            raise RuntimeError(
                "tavily_extract_url returned no extractable text: "
                f"url={truncate(normalized_target_url, 180)} | failed_results={truncate(str(failed_results), 240)}"
            )
        return {
            "target_url": normalized_target_url,
            "reader_url": self.api_url,
            "text_preview": text_preview,
            "content_length": len(text),
            "extract_depth": normalized_depth,
        }

    def _extract_json(
        self,
        target_url: str,
        *,
        query: str | None = None,
        chunks_per_source: int = 5,
        extract_depth: str = "basic",
    ) -> dict[str, Any]:
        key = str(self.api_key or "").strip()
        if not key:
            raise RuntimeError("tavily_extract_url requires TAVILY_API_KEY.")
        headers = {
            "User-Agent": "multi-agent-deep-research/0.1",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        }
        normalized_depth = str(extract_depth or "basic").strip().lower()
        if normalized_depth not in {"basic", "advanced"}:
            raise ValueError("extract_depth must be 'basic' or 'advanced'.")
        payload: dict[str, Any] = {
            "urls": [target_url],
            "extract_depth": normalized_depth,
            "include_images": False,
            "include_favicon": False,
            "include_usage": True,
            "format": "text",
            "timeout": max(1.0, min(float(self.timeout), 60.0)),
        }
        normalized_query = str(query or "").strip()
        if normalized_query:
            payload["query"] = truncate(normalized_query, 400)
            payload["chunks_per_source"] = max(1, min(int(chunks_per_source), 5))
        if self.verbose_console:
            query_status = "yes" if normalized_query else "no"
            print(
                f"[TOOL] tavily_extract_url target={truncate(target_url, 120)!r} query={query_status} depth={normalized_depth} key={self._key_summary()}",
                flush=True,
            )
        response = None
        last_error: requests.RequestException | None = None
        for attempt in range(2):
            try:
                response = requests.post(self.api_url, headers=headers, json=payload, timeout=self.timeout)
            except requests.RequestException as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                reason = truncate(str(exc), 240)
                raise RuntimeError(
                    "tavily_extract_url failed due to a network error: "
                    + " | ".join([f"url={self.api_url}", f"key={self._key_summary()}", f"reason={reason}"])
                ) from exc
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    time.sleep(0.4)
                    continue
            break
        if response is None:
            raise RuntimeError("tavily_extract_url failed without a response.") from last_error
        if response.status_code >= 400:
            body = self._safe_error_body(response)
            if self.verbose_console:
                print(
                    f"[TOOL-ERROR] tavily_extract_url status={response.status_code} key={self._key_summary()} body={truncate(body, 240)!r}",
                    flush=True,
                )
            raise RuntimeError(
                "tavily_extract_url failed with HTTP error: "
                + " | ".join(
                    [
                        f"status={response.status_code}",
                        f"url={self.api_url}",
                        f"key={self._key_summary()}",
                        f"body={truncate(body or '<empty>', 500)}",
                    ]
                )
            )
        try:
            payload_json = response.json()
        except ValueError as exc:
            raise RuntimeError("tavily_extract_url returned invalid JSON.") from exc
        return payload_json if isinstance(payload_json, dict) else {}

    @staticmethod
    def _clean_extracted_text(text: str) -> str:
        normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
        normalized = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", normalized)
        normalized = re.sub(r"\[[^\]]{0,80}\]\((?:https?://|mailto:)[^)]*\)", " ", normalized)
        normalized = re.sub(r"https?://\S+", " ", normalized)
        normalized = re.sub(r"data:image/[^\s)]+", " ", normalized)
        drop_exact = {
            "menu", "search", "subscribe", "sign in", "log in", "login", "register",
            "advertisement", "cookie", "cookies", "privacy policy", "terms of use",
            "skip to main content", "share", "facebook", "twitter", "linkedin", "email",
        }
        kept: list[str] = []
        previous = ""
        for raw_line in normalized.split("\n"):
            line = " ".join(raw_line.split()).strip()
            if not line:
                continue
            lowered = line.lower().strip(" |/-??")
            if lowered in drop_exact:
                continue
            if len(line) <= 2:
                continue
            if lowered == previous:
                continue
            previous = lowered
            kept.append(line)
        compact = " ".join(kept)
        compact = re.sub(r"\s+", " ", compact).strip()
        return compact

    @staticmethod
    def _safe_error_body(response: requests.Response) -> str:
        try:
            return response.text or ""
        except Exception:
            return ""

    def _key_summary(self) -> str:
        return "configured=yes" if str(self.api_key or "").strip() else "configured=no"
