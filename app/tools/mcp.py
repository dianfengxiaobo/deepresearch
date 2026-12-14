from __future__ import annotations

from typing import Any


class MCPClient:
    name = "mcp_client"

    def call_tool(self, tool_name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "status": "stub",
            "tool_name": tool_name,
            "payload": payload or {},
            "message": "TODO: attach real MCP transport and server discovery.",
        }
