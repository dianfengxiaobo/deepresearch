from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

from app.tools.base import ToolResult
from app.tools.citations import CitationManager
from app.tools.jina_live import JinaSearchTool
from app.tools.tavily_live import TavilySearchTool
from app.tools.mcp import MCPClient
from app.tools.pdf import PDFParserTool, PaperFetcherTool
from app.tools.pubmed_live import PubMedSearchTool
from app.tools.python_exec import PythonExecutorTool
from app.tools.renderer import ReportRenderer
from app.tools.search import DomainSearchTool, StubSearchTool, should_use_medical_tools
from app.utils.logging import truncate

if TYPE_CHECKING:
    from app.config import AppConfig


class ToolRegistry:
    def __init__(self, *, verbose_console: bool = False) -> None:
        self._tools: dict[str, object] = {}
        self.verbose_console = verbose_console

    def register(self, name: str, tool: object) -> None:
        self._tools[name] = tool

    def get(self, name: str) -> object:
        return self._tools[name]

    def list_tool_specs(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        tool_names = names or list(self._tools.keys())
        specs: list[dict[str, Any]] = []
        for name in tool_names:
            tool = self._tools.get(name)
            if tool is None:
                continue
            tool_spec = getattr(tool, "tool_spec", None)
            if callable(tool_spec):
                specs.append(tool_spec())
        return specs

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Tool '{name}' is not registered.")
        run = getattr(tool, "run", None)
        if not callable(run):
            raise TypeError(f"Tool '{name}' does not expose a callable run(...) method.")
        result = run(**dict(arguments or {}))
        if isinstance(result, list):
            return [self._normalize_output(item) for item in result]
        return self._normalize_output(result)

    def search(
        self,
        queries: list[str],
        *,
        max_tavily_calls_per_step: int | None = None,
        max_jina_calls_per_step: int | None = None,
        max_pubmed_calls_per_step: int | None = None,
        prefer_pubmed: bool = False,
        return_usage: bool = False,
    ) -> list[dict] | tuple[list[dict], dict[str, int]]:
        web_tool = self._tools.get("web_search") or self._tools.get("jina_search")
        scholarly_tool = self._tools.get("scholarly_search") or self._tools.get("pubmed_search")
        results: list[dict] = []
        unique_queries = [str(query).strip() for query in queries if str(query).strip()]
        if max_tavily_calls_per_step is None:
            max_tavily_calls_per_step = max_jina_calls_per_step
        if max_tavily_calls_per_step is None:
            max_tavily_calls_per_step = len(unique_queries)
        if max_pubmed_calls_per_step is None:
            max_pubmed_calls_per_step = len(unique_queries)
        usage = {"tavily_call_count": 0, "jina_call_count": 0, "pubmed_call_count": 0}
        query_cache: dict[tuple[str, str], list[dict]] = {}

        for query in unique_queries:
            executed_tool_ids: set[int] = set()
            web_limit = 5
            scholarly_limit = 2
            web_name = str(getattr(web_tool, "name", "web_search")).strip() or "web_search"
            scholarly_name = str(getattr(scholarly_tool, "name", "scholarly_search")).strip() or "scholarly_search"

            search_order: list[tuple[str, object | None, int]] = []
            if prefer_pubmed or should_use_medical_tools(query):
                search_order = [
                    (scholarly_name, scholarly_tool, scholarly_limit),
                    (web_name, web_tool, web_limit),
                ]
            else:
                search_order = [
                    (web_name, web_tool, web_limit),
                    (scholarly_name, scholarly_tool, scholarly_limit),
                ]

            for tool_name, tool, limit in search_order:
                if tool is None:
                    continue
                tool_id = id(tool)
                if tool_id in executed_tool_ids:
                    continue
                is_tavily_tool = "tavily" in tool_name.lower() or "jina" in tool_name.lower() or tool_name == "web_search"
                is_pubmed_tool = "pubmed" in tool_name.lower()
                if is_tavily_tool and usage["tavily_call_count"] >= max(0, int(max_tavily_calls_per_step)):
                    continue
                if is_pubmed_tool and usage["pubmed_call_count"] >= max(0, int(max_pubmed_calls_per_step)):
                    continue

                executed_tool_ids.add(tool_id)
                cache_key = (tool_name, query)
                if cache_key in query_cache:
                    cached_results = list(query_cache[cache_key])
                    self._verbose_print(
                        f"[TOOL-CACHE] {tool_name} query=\"{truncate(query, 80)}\" count={len(cached_results)}"
                    )
                    results.extend(cached_results)
                    continue
                try:
                    if tool_name not in {"jina_search", "tavily_search"}:
                        self._verbose_print(f"[TOOL] {tool_name} query=\"{truncate(query, 80)}\" limit={limit}")
                    if is_tavily_tool:
                        usage["tavily_call_count"] += 1
                        usage["jina_call_count"] += 1
                    if is_pubmed_tool:
                        usage["pubmed_call_count"] += 1
                    normalized_results = [self._normalize_output(item) for item in tool.run(query=query, limit=limit)]
                    query_cache[cache_key] = list(normalized_results)
                    self._verbose_print(f"[TOOL-RESULT] {tool_name} count={len(normalized_results)}")
                    results.extend(normalized_results)
                except Exception as exc:
                    query_cache[cache_key] = []
                    self._verbose_print(f"[TOOL-ERROR] {tool_name} error=\"{truncate(str(exc), 240)}\"")

            if should_use_medical_tools(query):
                for name in ("pubmed", "pmc", "clinicaltrials", "who_guidelines", "openfda"):
                    tool = self._tools.get(name)
                    if tool is None:
                        continue
                    tool_id = id(tool)
                    if tool_id in executed_tool_ids:
                        continue
                    executed_tool_ids.add(tool_id)
                    try:
                        self._verbose_print(f"[TOOL] {name} query=\"{truncate(query, 80)}\" limit=1")
                        if "pubmed" in name.lower():
                            usage["pubmed_call_count"] += 1
                        extra_results = [self._normalize_output(item) for item in tool.run(query=query, limit=1)]
                        self._verbose_print(f"[TOOL-RESULT] {name} count={len(extra_results)}")
                        results.extend(extra_results)
                    except Exception as exc:
                        self._verbose_print(f"[TOOL-ERROR] {name} error=\"{truncate(str(exc), 240)}\"")
        if return_usage:
            return results, usage
        return results

    @staticmethod
    def _normalize_output(item: Any) -> Any:
        if isinstance(item, ToolResult):
            return item.model_dump()
        if hasattr(item, "model_dump") and callable(item.model_dump):
            return item.model_dump()
        if isinstance(item, Mapping):
            return dict(item)
        return {"value": item}

    def _verbose_print(self, message: str) -> None:
        if self.verbose_console:
            print(message, flush=True)


def create_default_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register("web_search", StubSearchTool(name="web_search", source_type="web"))
    registry.register("scholarly_search", StubSearchTool(name="scholarly_search", source_type="paper"))
    registry.register("paper_fetcher", PaperFetcherTool())
    registry.register("pdf_parser", PDFParserTool())
    registry.register("python_executor", PythonExecutorTool())
    registry.register("citation_manager", CitationManager())
    registry.register("report_renderer", ReportRenderer())
    registry.register("mcp_client", MCPClient())
    registry.register("pubmed", DomainSearchTool(name="pubmed", domain_label="pubmed"))
    registry.register("pmc", DomainSearchTool(name="pmc", domain_label="pmc"))
    registry.register("clinicaltrials", DomainSearchTool(name="clinicaltrials", domain_label="clinicaltrials"))
    registry.register("who_guidelines", DomainSearchTool(name="who_guidelines", domain_label="who_guidelines"))
    registry.register("openfda", DomainSearchTool(name="openfda", domain_label="openfda"))
    return registry


def create_live_tool_registry(config: "AppConfig") -> ToolRegistry:
    registry = ToolRegistry(verbose_console=config.verbose_console)
    tool_timeout = max(30, int(config.default.timeout))
    if config.tavily_api_key:
        web_tool = TavilySearchTool(
            api_key=config.tavily_api_key,
            timeout=tool_timeout,
            verbose_console=config.verbose_console,
        )
        registry.register("tavily_search", web_tool)
    else:
        web_tool = JinaSearchTool(
            api_key=config.jina_api_key,
            timeout=tool_timeout,
            verbose_console=config.verbose_console,
        )
        registry.register("jina_search", web_tool)
    pubmed_tool = PubMedSearchTool(
        api_key=config.ncbi_api_key,
        email=config.ncbi_email,
        tool=config.ncbi_tool,
        timeout=tool_timeout,
        verbose_console=config.verbose_console,
    )
    registry.register("pubmed_search", pubmed_tool)
    # Alias live tools so fallback search() can operate in the same shape.
    registry.register("web_search", web_tool)
    registry.register("scholarly_search", pubmed_tool)
    registry.register("pubmed", pubmed_tool)
    registry.register("citation_manager", CitationManager())
    registry.register("report_renderer", ReportRenderer())
    return registry


