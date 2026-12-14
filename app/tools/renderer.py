from __future__ import annotations

from pathlib import Path


class ReportRenderer:
    def render_markdown(self, markdown: str, output_path: Path) -> Path:
        output_path.write_text(markdown, encoding="utf-8")
        return output_path
