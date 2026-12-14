from __future__ import annotations

from pathlib import Path
from typing import Any

from app.tools.base import BaseTool


class PythonExecutorTool(BaseTool):
    name = "python_executor"

    def run(self, code: str, workdir: str | None = None) -> dict[str, Any]:
        return {
            "status": "stub",
            "workdir": str(Path(workdir or ".").resolve()),
            "code_preview": code[:200],
            "message": "TODO: wire controlled Python execution for data workflows.",
        }
