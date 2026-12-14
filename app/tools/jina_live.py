from __future__ import annotations

import re
import time
from urllib.parse import urlencode

import requests

from app.tools.base import BaseTool, ToolResult
from app.utils.logging import truncate


_JINA_LINE_PATTERN = re.compile(r"^\[(?P<rank>\d+)\]\s*(?P<field>Title|URL Source|Description|Date):\s*(?P<value>.*)$")


class JinaSearchTool(BaseTool):
    name = "jina_search"
    description = (
        "General web search for normal internet sources: official websites, institutions, news, guides, "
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
                "description": "Maximum number of results to return (1-5).",
                "default": 3,
                "minimum": 1,
                "maximum": 5,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    api_url = "https://s.jina.ai/"

    def __init__(self, *, api_key: str | None = None, timeout: int = 30, verbose_console: bool = False):
        self.api_key = api_key
        self.timeout = timeout
        self.verbose_console = verbose_console

    def run(self, query: str, limit: int = 3) -> list[ToolResult]:
        normalized_query = str(query).strip()
        if not normalized_query:
            return []
        safe_limit = max(1, min(int(limit), 5))
        raw_text = self._search_text(normalized_query, limit=safe_limit)
        parsed = self._parse_search_summary(raw_text)

        fallback_url = f"{self.api_url}?{urlencode({'q': normalized_query})}"
        results: list[ToolResult] = []
        for item in parsed[:safe_limit]:
            title = str(item.get("Title", "")).strip() or f"{normalized_query} result"
            url = str(item.get("URL Source", "")).strip() or fallback_url
            description = str(item.get("Description", "")).strip()
            date = str(item.get("Date", "")).strip()
            snippet = description or f"General web search hit for '{normalized_query}'."
            if date:
                snippet = f"{snippet} Date: {date}."
            results.append(
                ToolResult(
                    title=title,
                    url=url,
                    source_type="web",
                    snippet=snippet,
                    confidence=0.62,
                    raw_metadata={
                        "query": normalized_query,
                        "provider": "jina_s",
                        "rank": item.get("_rank"),
                        "date": date,
                    },
                )
            )

        if results:
            return results

        preview = " ".join(raw_text.split())
        if len(preview) > 500:
            preview = f"{preview[:497]}..."
        return [
            ToolResult(
                title=f"{normalized_query} search result",
                url=fallback_url,
                source_type="web",
                snippet=preview or f"No structured result parsed for '{normalized_query}'.",
                confidence=0.55,
                raw_metadata={
                    "query": normalized_query,
                    "provider": "jina_s",
                    "unparsed": True,
                },
            )
        ]

    def _search_text(self, query: str, *, limit: int) -> str:
        request_url = f"{self.api_url}?{urlencode({'q': query})}"
        headers = {
            "User-Agent": "multi-agent-deep-research/0.1",
            "Accept": "text/plain; charset=utf-8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        key = str(self.api_key or "").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        auth_header_present = "Authorization" in headers
        auth_value = "yes" if auth_header_present else "no"
        key_summary = self._key_summary()
        if self.verbose_console:
            print(
                f"[TOOL] jina_search query=\"{truncate(query, 80)}\" limit={limit} auth={auth_value} key={key_summary}",
                flush=True,
            )
        response = None
        last_error: requests.RequestException | None = None
        for attempt in range(2):
            try:
                response = requests.get(
                    request_url,
                    headers=headers,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                reason = truncate(str(exc), 240)
                details = [
                    f"url={request_url}",
                    f"auth_header={auth_value}",
                    f"key={key_summary}",
                    f"reason={reason}",
                ]
                if not key:
                    details.append("hint=JINA_API_KEY is not set")
                raise RuntimeError("jina_search failed due to a network error: " + " | ".join(details)) from exc
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    time.sleep(0.4)
                    continue
            break
        if response is None:
            raise RuntimeError("jina_search failed without a response.") from last_error
        response.encoding = "utf-8"

        if response.status_code >= 400:
            error_body = self._safe_error_body(response)
            body_preview = truncate(error_body or "<empty>", 500)
            details = [
                f"status={response.status_code}",
                f"url={request_url}",
                f"auth_header={auth_value}",
                f"key={key_summary}",
                f"body={body_preview}",
            ]
            if not key:
                details.append("hint=JINA_API_KEY is not set")
            if self.verbose_console:
                print(
                    f"[TOOL-ERROR] jina_search status={response.status_code} auth={auth_value} key={key_summary} body=\"{truncate(body_preview, 240)}\"",
                    flush=True,
                )
            raise RuntimeError("jina_search failed with HTTP error: " + " | ".join(details))
        return response.text

    @staticmethod
    def _safe_error_body(response: requests.Response) -> str:
        try:
            text = response.text
        except Exception:
            return ""
        return text or ""

    def _key_summary(self) -> str:
        return "configured=yes" if str(self.api_key or "").strip() else "configured=no"

    @staticmethod
    def _parse_search_summary(text: str) -> list[dict[str, str | int]]:
        blocks: dict[int, dict[str, str | int]] = {}
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            match = _JINA_LINE_PATTERN.match(line)
            if not match:
                continue
            rank = int(match.group("rank"))
            field = match.group("field")
            value = match.group("value").strip()
            block = blocks.setdefault(rank, {"_rank": rank})
            block[field] = value
        return [blocks[rank] for rank in sorted(blocks)]


class JinaReaderTool(BaseTool):
    name = "jina_read_url"
    description = "Internal URL reader for hydration of shortlisted web candidates."
    input_schema = {
        "type": "object",
        "properties": {
            "target_url": {
                "type": "string",
                "description": "Absolute HTTP(S) URL to read via r.jina.ai.",
            },
            "max_chars": {
                "type": "integer",
                "description": "Maximum preview characters returned from page text.",
                "default": 1800,
                "minimum": 200,
                "maximum": 6000,
            },
        },
        "required": ["target_url"],
        "additionalProperties": False,
    }
    api_url = "https://r.jina.ai/"

    def __init__(self, *, api_key: str | None = None, timeout: int = 30, verbose_console: bool = False):
        self.api_key = api_key
        self.timeout = timeout
        self.verbose_console = verbose_console

    def run(self, target_url: str, max_chars: int = 1800) -> dict[str, str | int]:
        normalized_target_url = str(target_url).strip()
        if not normalized_target_url:
            raise ValueError("target_url is required for jina_read_url.")
        lowered_url = normalized_target_url.lower()
        if not (lowered_url.startswith("http://") or lowered_url.startswith("https://")):
            raise ValueError("target_url must be an absolute http/https URL.")
        if lowered_url.endswith(".pdf"):
            raise RuntimeError("jina_read_url does not support PDF URLs in this hydration phase.")

        key = str(self.api_key or "").strip()
        if not key:
            raise RuntimeError("jina_read_url requires JINA_API_KEY.")

        safe_max_chars = max(200, min(int(max_chars), 6000))
        request_url = f"{self.api_url}{normalized_target_url}"
        headers = {
            "Authorization": f"Bearer {key}",
            "User-Agent": "multi-agent-deep-research/0.1",
            "Accept": "text/plain; charset=utf-8",
            "X-Remove-Selector": "header, nav, footer, aside, .sidebar, .ads, .advertisement",
            "X-Retain-Images": "none",
            "X-Target-Selector": "body",
        }
        if self.verbose_console:
            print(
                f"[TOOL] jina_read_url target=\"{truncate(normalized_target_url, 120)}\" key={self._key_summary()}",
                flush=True,
            )
        response = None
        last_error: requests.RequestException | None = None
        for attempt in range(2):
            try:
                response = requests.get(
                    request_url,
                    headers=headers,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = exc
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                reason = truncate(str(exc), 240)
                raise RuntimeError(
                    "jina_read_url failed due to a network error: "
                    f"url={truncate(request_url, 180)} | key={self._key_summary()} | reason={reason}"
                ) from exc
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    time.sleep(0.4)
                    continue
            break
        if response is None:
            raise RuntimeError("jina_read_url failed without a response.") from last_error

        response.encoding = "utf-8"
        if response.status_code >= 400:
            body_preview = truncate(self._safe_error_body(response) or "<empty>", 500)
            raise RuntimeError(
                "jina_read_url failed with HTTP error: "
                f"status={response.status_code} | url={truncate(request_url, 180)} | "
                f"key={self._key_summary()} | body={body_preview}"
            )

        text = str(response.text or "")
        compact = " ".join(text.split())
        text_preview = truncate(compact, safe_max_chars)
        return {
            "target_url": normalized_target_url,
            "reader_url": request_url,
            "text_preview": text_preview,
            "content_length": len(text),
        }

    @staticmethod
    def _safe_error_body(response: requests.Response) -> str:
        try:
            text = response.text
        except Exception:
            return ""
        return text or ""

    def _key_summary(self) -> str:
        return "configured=yes" if str(self.api_key or "").strip() else "configured=no"
