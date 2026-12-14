from __future__ import annotations

from pathlib import Path
from typing import Any

from app.tools.base import BaseTool
from app.utils.ids import slugify


class PaperFetcherTool(BaseTool):
    name = "paper_fetcher"

    def run(self, url: str, destination_dir: str | None = None) -> dict[str, Any]:
        target_dir = Path(destination_dir or ".")
        filename = f"{slugify(url)}.txt"
        return {
            "status": "stub",
            "url": url,
            "placeholder_path": str(target_dir / filename),
            "message": "TODO: fetch PDF or paper full text via provider-specific adapters.",
        }


class PDFParserTool(BaseTool):
    name = "pdf_parser"

    def run(self, file_path: str) -> dict[str, Any]:
        return {
            "status": "stub",
            "file_path": file_path,
            "extracted_text": "",
            "message": "TODO: parse PDF and extract sections, tables, and figures.",
        }
