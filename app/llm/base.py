from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping


class LLMError(RuntimeError):
    """Base LLM execution error."""


class LLMConfigurationError(LLMError):
    """Raised when a provider client is misconfigured."""


class LLMToolNotSupportedError(LLMError):
    """Raised when tool-calling is not supported by the current LLM service/client."""


@dataclass(slots=True)
class LLMToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LLMToolResponse:
    content: str = ""
    tool_calls: list[LLMToolCall] = field(default_factory=list)


class BaseLLMClient(ABC):
    provider_name: str

    @abstractmethod
    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        raise NotImplementedError

    def complete_with_tools(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> LLMToolResponse:
        raise LLMToolNotSupportedError(f"{self.provider_name} does not support complete_with_tools(...).")

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        timeout: int,
    ) -> str:
        """Return a JSON response when the provider has no native JSON mode."""
        return self.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )


class AbstractLLMService(ABC):
    @abstractmethod
    def complete(self, role: str, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError

    def complete_with_tools(
        self,
        role: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMToolResponse:
        raise LLMToolNotSupportedError(f"Role '{role}' does not support tool-calling in this LLM service.")

    def complete_json(self, role: str, system_prompt: str, user_prompt: str) -> str:
        """Request JSON while keeping test/offline services backward compatible."""
        return self.complete(role, system_prompt, user_prompt)


class StaticLLMService(AbstractLLMService):
    def __init__(self, responses: Mapping[str, str] | None = None):
        self._responses = dict(responses or {})

    def complete(self, role: str, system_prompt: str, user_prompt: str) -> str:
        if role in self._responses:
            return self._responses[role]
        return self._default_response(role)

    @staticmethod
    def _default_response(role: str) -> str:
        if role == "background_researcher":
            return (
                "## Normalized Query\n"
                "Clarify the research question, scope, and decision context.\n\n"
                "## Background Notes\n"
                "This topic benefits from terminology cleanup, scope control, and contrastive evidence.\n\n"
                "## Candidate Search Terms\n"
                "- foundational concepts\n"
                "- benchmark evidence\n"
                "- structured dataset"
            )
        if role == "planner":
            raise LLMConfigurationError(
                "StaticLLMService requires an explicit 'planner' response; "
                "fixed Planner outline templates are not provided by application code."
            )
        if role == "retriever":
            return "\n".join(
                [
                    "foundational overview",
                    "recent evidence summary",
                    "contradictory findings",
                    "structured dataset",
                ]
            )
        if role == "analyst":
            return (
                "## Analysis Notes\n"
                "The current evidence set is directionally consistent and sufficient for a v0 report.\n\n"
                "## Evidence Gaps\n"
                "- None critical for a first-pass report.\n\n"
                "## Section Synthesis\n"
                "- Executive Summary: Focus on the main answer and major constraints.\n"
                "- Background and Scope: Explain definitions, scope boundaries, and terminology.\n"
                "- Evidence Review: Compare the strongest sources and note confidence.\n"
                "- Risks and Open Questions: Surface unresolved issues and what to verify next."
            )
        if role == "writer":
            return (
                "The evidence indicates a clear first-pass answer, with important scope boundaries and confidence limits. "
                "Key sources align on the main pattern while leaving some details unresolved [S1,S2]."
            )
        return ""
