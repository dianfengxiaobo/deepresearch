from __future__ import annotations

import http.client
import ssl
import threading
import time
from collections.abc import Callable
from typing import TypeVar

from app.config import AppConfig, ModelSettings
from app.llm.base import AbstractLLMService, BaseLLMClient, LLMConfigurationError, LLMToolNotSupportedError, LLMToolResponse
from app.llm.providers.aliyun import AliyunClient
from app.llm.providers.deepseek import DeepSeekClient
from app.llm.providers.openrouter import OpenRouterClient
from app.llm.providers.volcengine import VolcengineAgentPlanClient


_ResponseT = TypeVar("_ResponseT")
_LLM_RETRY_ATTEMPTS = 5
_LLM_RETRY_DELAY_SECONDS = 30.0


def _exception_chain(exc: BaseException):
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        next_exc = current.__cause__ or current.__context__
        current = next_exc if isinstance(next_exc, BaseException) else None


def _is_retryable_llm_error(exc: BaseException) -> bool:
    if isinstance(exc, (LLMConfigurationError, LLMToolNotSupportedError)):
        return False

    retryable_types = (
        TimeoutError,
        ConnectionError,
        http.client.HTTPException,
        ssl.SSLError,
    )
    if any(isinstance(item, retryable_types) for item in _exception_chain(exc)):
        return True

    message = str(exc).lower()
    retryable_markers = (
        "timed out",
        "timeout",
        "network error",
        "connection reset",
        "connection aborted",
        "connection refused",
        "remote end closed connection",
        "broken pipe",
        "bad status line",
        "ssl",
        "tls",
        "incomplete api response",
        "malformed/incomplete api response",
        "temporarily unavailable",
        "too many requests",
        "http 408",
        "http 409",
        "http 425",
        "http 429",
        "http 500",
        "http 502",
        "http 503",
        "http 504",
    )
    return any(marker in message for marker in retryable_markers)


class LLMFactory:
    @staticmethod
    def create_client(settings: ModelSettings) -> BaseLLMClient:
        if settings.provider == "aliyun":
            return AliyunClient(api_key=settings.api_key, model=settings.model, base_url=settings.base_url)
        if settings.provider == "deepseek":
            return DeepSeekClient(api_key=settings.api_key, model=settings.model)
        if settings.provider == "openrouter":
            return OpenRouterClient(api_key=settings.api_key, model=settings.model)
        if settings.provider == "volcengine":
            return VolcengineAgentPlanClient(api_key=settings.api_key, model=settings.model)
        raise ValueError(f"Unsupported provider: {settings.provider}")


class ProviderLLMService(AbstractLLMService):
    def __init__(self, config: AppConfig):
        self.config = config
        self._thread_local = threading.local()
        self._counter_lock = threading.Lock()
        self.call_count = 0
        self.calls_by_role: dict[str, int] = {}
        self.max_output_token_budget = 0
        self.last_call_usage = None

    @property
    def last_call_usage(self):
        return getattr(self._thread_local, "last_call_usage", None)

    @last_call_usage.setter
    def last_call_usage(self, value) -> None:
        self._thread_local.last_call_usage = value

    def _record_call(self, role: str, max_tokens: int) -> None:
        with self._counter_lock:
            self.call_count += 1
            self.calls_by_role[role] = self.calls_by_role.get(role, 0) + 1
            self.max_output_token_budget += max(0, int(max_tokens))

    def _client_for(self, settings: ModelSettings) -> BaseLLMClient:
        clients = getattr(self._thread_local, "clients", None)
        if clients is None:
            clients = {}
            self._thread_local.clients = clients
        cache_key = (settings.provider, settings.model, settings.base_url, settings.api_key)
        if cache_key not in clients:
            clients[cache_key] = LLMFactory.create_client(settings)
        return clients[cache_key]

    def _request_with_retries(
        self,
        *,
        role: str,
        max_tokens: int,
        operation: Callable[[], _ResponseT],
    ) -> _ResponseT:
        last_exc: BaseException | None = None
        for attempt in range(1, _LLM_RETRY_ATTEMPTS + 1):
            self._record_call(role, max_tokens)
            try:
                return operation()
            except Exception as exc:
                last_exc = exc
                if attempt >= _LLM_RETRY_ATTEMPTS or not _is_retryable_llm_error(exc):
                    raise
                if self.config.verbose_console:
                    print(
                        f"[LLM-RETRY] role={role} attempt={attempt}/{_LLM_RETRY_ATTEMPTS} "
                        f"reason={str(exc)[:180]!r}",
                        flush=True,
                    )
                time.sleep(_LLM_RETRY_DELAY_SECONDS)
        raise RuntimeError("LLM request failed without raising a concrete exception.") from last_exc

    def complete(self, role: str, system_prompt: str, user_prompt: str) -> str:
        settings = self.config.resolve_role(role)
        client = self._client_for(settings)
        self.last_call_usage = None
        result = self._request_with_retries(
            role=role,
            max_tokens=settings.max_tokens,
            operation=lambda: client.complete(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                timeout=settings.timeout,
            ),
        )
        self.last_call_usage = getattr(client, "last_response_usage", None)
        return result

    def complete_with_tools(
        self,
        role: str,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
    ) -> LLMToolResponse:
        settings = self.config.resolve_role(role)
        client = self._client_for(settings)
        self.last_call_usage = None
        result = self._request_with_retries(
            role=role,
            max_tokens=settings.max_tokens,
            operation=lambda: client.complete_with_tools(
                messages=messages,
                tools=tools,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                timeout=settings.timeout,
            ),
        )
        self.last_call_usage = getattr(client, "last_response_usage", None)
        return result

    def complete_json(self, role: str, system_prompt: str, user_prompt: str) -> str:
        settings = self.config.resolve_role(role)
        client = self._client_for(settings)
        self.last_call_usage = None
        result = self._request_with_retries(
            role=role,
            max_tokens=settings.max_tokens,
            operation=lambda: client.complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                timeout=settings.timeout,
            ),
        )
        self.last_call_usage = getattr(client, "last_response_usage", None)
        return result
