from __future__ import annotations

import json
from http.client import IncompleteRead
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.llm.base import BaseLLMClient, LLMConfigurationError, LLMError, LLMToolCall, LLMToolResponse


class VolcengineAgentPlanClient(BaseLLMClient):
    """OpenAI-compatible client for Volcengine Ark Agent Plan.

    Agent Plan uses its dedicated OpenAI-compatible route. Keep this separate
    from the normal Ark pay-as-you-go endpoint so package quota is not
    accidentally bypassed.
    """

    provider_name = "volcengine"
    api_url = "https://ark.cn-beijing.volces.com/api/plan/v3/chat/completions"

    def __init__(self, *, api_key: str | None, model: str):
        self.api_key = api_key
        self.model = model
        self.last_response_usage = None

    def _capture_usage(self, data: dict[str, Any]) -> None:
        raw_usage = data.get("usage")
        usage = dict(raw_usage) if isinstance(raw_usage, dict) else {}
        finish_reason = ""
        try:
            finish_reason = str(data.get("choices", [])[0].get("finish_reason", "") or "")
        except (IndexError, AttributeError, TypeError):
            finish_reason = ""
        usage["_response_model"] = str(data.get("model", "") or "")
        usage["_generation_id"] = str(data.get("id", "") or "")
        usage["_finish_reason"] = finish_reason
        self.last_response_usage = usage

    def _require_api_key(self) -> None:
        if not self.api_key:
            raise LLMConfigurationError(
                "ARK_API_KEY is required for the Volcengine Agent Plan provider. "
                "Use the dedicated API key shown on the Agent Plan subscription page."
            )

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        self._require_api_key()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = self._post_chat_completion(payload=payload, timeout=timeout)
        self._capture_usage(data)
        message = self._extract_message(data)
        return self._coerce_content(message.get("content")).strip()

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        self._require_api_key()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = self._post_chat_completion(payload=payload, timeout=timeout)
        self._capture_usage(data)
        message = self._extract_message(data)
        return self._coerce_content(message.get("content")).strip()

    def complete_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> LLMToolResponse:
        self._require_api_key()
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = self._post_chat_completion(payload=payload, timeout=timeout)
        self._capture_usage(data)
        message = self._extract_message(data)
        content = self._coerce_content(message.get("content")).strip()
        parsed_calls: list[LLMToolCall] = []
        for index, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function", {}) if isinstance(call, dict) else {}
            name = str(function.get("name", "")).strip()
            if not name:
                raise LLMError("Volcengine Agent Plan returned a tool call without a function name.")
            call_id = str(call.get("id") or f"call_{index + 1}")
            arguments = self._parse_tool_arguments(function.get("arguments"))
            parsed_calls.append(LLMToolCall(call_id=call_id, name=name, arguments=arguments))
        return LLMToolResponse(content=content, tool_calls=parsed_calls)

    def _post_chat_completion(self, *, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
        request = Request(
            self.api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                status_code = getattr(response, "status", None) or getattr(response, "code", None) or "unknown"
                content_type = str(response.headers.get("Content-Type", "unknown") or "unknown")
                try:
                    raw_body = response.read()
                except IncompleteRead as exc:
                    partial = bytes(exc.partial or b"")
                    raise LLMError(
                        "Volcengine Agent Plan returned an incomplete API response "
                        f"(HTTP status={status_code}, Content-Type={content_type}, "
                        f"body_length={len(partial)}, error_type=IncompleteRead)."
                    ) from exc
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise LLMError(
                        "Volcengine Agent Plan returned a malformed/incomplete API response "
                        f"(HTTP status={status_code}, Content-Type={content_type}, "
                        f"body_length={len(raw_body)}, error_type={type(exc).__name__})."
                    ) from exc
        except HTTPError as exc:
            detail = ""
            try:
                error_payload = json.loads(exc.read().decode("utf-8", errors="replace"))
                error_object = error_payload.get("error", {}) if isinstance(error_payload, dict) else {}
                if isinstance(error_object, dict):
                    detail = str(error_object.get("message", "") or "").strip()
                elif error_object:
                    detail = str(error_object).strip()
                if not detail and isinstance(error_payload, dict):
                    detail = str(error_payload.get("message", "") or "").strip()
            except (OSError, ValueError, TypeError):
                detail = ""
            suffix = f": {detail[:300]}" if detail else ""
            raise LLMError(f"Volcengine Agent Plan request failed with HTTP {exc.code}{suffix}.") from exc
        except URLError as exc:
            raise LLMError("Volcengine Agent Plan request failed due to a network error.") from exc

        if not isinstance(data, dict):
            raise LLMError("Volcengine Agent Plan response format was not recognized.")
        error_object = data.get("error")
        if error_object:
            if isinstance(error_object, dict):
                message = str(error_object.get("message", "") or error_object.get("code", "") or "unknown API error").strip()
            else:
                message = str(error_object).strip()
            raise LLMError(f"Volcengine Agent Plan returned an API error: {message[:300]}")
        return data

    @staticmethod
    def _extract_message(data: dict[str, Any]) -> dict[str, Any]:
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Volcengine Agent Plan response format was not recognized.") from exc
        if not isinstance(message, dict):
            raise LLMError("Volcengine Agent Plan response message format was not recognized.")
        return message

    @staticmethod
    def _coerce_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        text_parts.append(text)
            return "".join(text_parts)
        if content is None:
            return ""
        return str(content)

    @staticmethod
    def _parse_tool_arguments(arguments: Any) -> dict[str, Any]:
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            if not arguments.strip():
                return {}
            try:
                parsed = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise LLMError("Volcengine Agent Plan returned invalid JSON in tool arguments.") from exc
            if isinstance(parsed, dict):
                return parsed
        raise LLMError("Volcengine Agent Plan returned tool arguments in an unsupported format.")
