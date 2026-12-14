from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Any

from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    title: str
    url: str
    source_type: str
    snippet: str = ""
    locator: str | None = None
    confidence: float = 0.5
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class BaseTool(ABC):
    name: str
    description: str = ""
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }

    def tool_spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description or f"Tool {self.name}.",
                "parameters": deepcopy(self.input_schema),
            },
        }

    @abstractmethod
    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError
