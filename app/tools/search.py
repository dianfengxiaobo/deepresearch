from __future__ import annotations

from app.tools.base import BaseTool, ToolResult
from app.utils.ids import slugify


DATA_KEYWORDS = {"dataset", "data", "market", "trend", "rate", "prevalence", "statistics"}
MEDICAL_KEYWORDS = {"trial", "drug", "clinical", "therapy", "disease", "patient", "medical"}


class StubSearchTool(BaseTool):
    def __init__(self, name: str, source_type: str):
        self.name = name
        self.source_type = source_type
        self._cache: dict[tuple[str, int], list[ToolResult]] = {}

    def run(self, query: str, limit: int = 5) -> list[ToolResult]:
        cache_key = (query, limit)
        if cache_key in self._cache:
            return self._cache[cache_key]

        query_slug = slugify(query, max_length=40)
        prefix = query.strip().capitalize()
        results = [
            ToolResult(
                title=f"{prefix} overview",
                url=f"https://example.org/{query_slug}/overview",
                source_type=self.source_type,
                snippet=f"High-level background and context for '{query}'.",
                confidence=0.63,
            ),
            ToolResult(
                title=f"{prefix} evidence summary",
                url=f"https://example.org/{query_slug}/evidence",
                source_type=self.source_type,
                snippet=f"Summary findings and benchmark data related to '{query}'.",
                confidence=0.68,
            ),
        ]
        if self.source_type == "paper":
            results.append(
                ToolResult(
                    title=f"{prefix} peer-reviewed study",
                    url=f"https://papers.example.org/{query_slug}",
                    source_type="paper",
                    locator="Abstract",
                    snippet=f"Research article discussing methodology, results, and limitations for '{query}'.",
                    confidence=0.77,
                )
            )
        if any(keyword in query.lower() for keyword in DATA_KEYWORDS):
            results.append(
                ToolResult(
                    title=f"{prefix} structured dataset",
                    url=f"https://data.example.org/{query_slug}.csv",
                    source_type="dataset",
                    snippet=f"Structured rows capturing comparative values for '{query}'.",
                    confidence=0.74,
                    raw_metadata={
                        "dataset_columns": ["label", "value"],
                        "dataset_rows": [
                            {"label": "Baseline", "value": 42},
                            {"label": "Current", "value": 57},
                            {"label": "Projected", "value": 63},
                        ],
                    },
                )
            )

        self._cache[cache_key] = results[:limit]
        return self._cache[cache_key]


class DomainSearchTool(StubSearchTool):
    def __init__(self, name: str, domain_label: str):
        super().__init__(name=name, source_type=domain_label)

    def run(self, query: str, limit: int = 2) -> list[ToolResult]:
        base_results = super().run(query, limit=limit)
        for result in base_results:
            result.raw_metadata["domain_tool"] = self.name
        return base_results


def should_use_medical_tools(query: str) -> bool:
    return any(keyword in query.lower() for keyword in MEDICAL_KEYWORDS)
