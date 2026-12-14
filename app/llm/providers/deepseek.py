from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.llm.base import BaseLLMClient, LLMConfigurationError, LLMError, LLMToolCall, LLMToolResponse


class DeepSeekClient(BaseLLMClient):
    provider_name = "deepseek"
    api_url = "https://api.deepseek.com/chat/completions"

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

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        if not self.api_key:
            raise LLMConfigurationError("DEEPSEEK_API_KEY is required for the DeepSeek provider.")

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
        if not self.api_key:
            raise LLMConfigurationError("DEEPSEEK_API_KEY is required for the DeepSeek provider.")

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
        if not self.api_key:
            raise LLMConfigurationError("DEEPSEEK_API_KEY is required for the DeepSeek provider.")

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
                raise LLMError("DeepSeek returned a tool call without a function name.")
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
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise LLMError(f"DeepSeek request failed with HTTP {exc.code}.") from exc
        except URLError as exc:
            raise LLMError("DeepSeek request failed due to a network error.") from exc
        if not isinstance(data, dict):
            raise LLMError("DeepSeek response format was not recognized.")
        return data

    @staticmethod
    def _extract_message(data: dict[str, Any]) -> dict[str, Any]:
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("DeepSeek response format was not recognized.") from exc
        if not isinstance(message, dict):
            raise LLMError("DeepSeek response message format was not recognized.")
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
                raise LLMError("DeepSeek returned invalid JSON in tool arguments.") from exc
            if isinstance(parsed, dict):
                return parsed
        raise LLMError("DeepSeek returned tool arguments in an unsupported format.")
