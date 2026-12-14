from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import load_config
from app.graph.builder import build_graph, build_runtime
from app.graph.state import create_initial_state
from app.main import _prepare_resumed_output_language, _write_outline_artifacts
from app.tools.citations import CitationManager
from app.tools.pubmed_live import PubMedSearchTool
from app.tools.registry import ToolRegistry, create_live_tool_registry
from app.tools.renderer import ReportRenderer
from app.utils.ids import slugify
from app.utils.language import resolve_output_language
from app.utils.experiment import classify_final_status


def _to_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _ordered_outline_nodes(state: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(
        list(state.get("outline_nodes", []) or []),
        key=lambda node: (
            _to_int(node.get("order", 0)),
            _to_int(node.get("depth", 1)),
            str(node.get("node_id", "")),
        ),
        )


def _chapter_nodes(state: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = _ordered_outline_nodes(state)
    leaf_nodes = [node for node in nodes if bool(node.get("is_leaf", True))]
    return leaf_nodes or nodes


def _build_stats(state: dict[str, Any]) -> dict[str, Any]:
    outline_nodes = _ordered_outline_nodes(state)
    chapter_nodes = _chapter_nodes(state)
    title_by_id = {
        str(node.get("node_id", "")): str(node.get("title", "")).strip()
        for node in outline_nodes
        if str(node.get("node_id", "")).strip()
    }
    outline_question_count = sum(
        len(list(node.get("open_questions", []) or [])) for node in outline_nodes
        )

    retrieval_by_node: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "tavily_calls": 0,
            "pubmed_calls": 0,
            "total_tool_calls": 0,
            "baseline_rounds": 0,
            "targeted_rounds": 0,
            "retriever_invocations": 0,
        }
        )
    writer_by_node: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "writer_invocations": 0,
            "writer_initial_invocations": 0,
            "writer_rewrite_invocations": 0,
            "writer_external_tool_calls": 0,
        }
        )

    for log in state.get("run_logs", []) or []:
        if not isinstance(log, dict):
            continue
        extra = dict(log.get("extra", {}) or {})
        if log.get("node_name") == "retriever":
            node_id = str(extra.get("node_id") or "").strip()
            if not node_id:
                summary = str(log.get("output_summary", ""))
                node_id = summary.split("|", 1)[0].strip()
            if not node_id or node_id == "GLOBAL":
                continue
            item = retrieval_by_node[node_id]
            tavily_calls = _to_int(extra.get("tavily_call_count", extra.get("jina_call_count")))
            pubmed_calls = _to_int(extra.get("pubmed_call_count"))
            item["tavily_calls"] += tavily_calls
            item["pubmed_calls"] += pubmed_calls
            item["total_tool_calls"] += tavily_calls + pubmed_calls
            item["baseline_rounds"] += _to_int(extra.get("baseline_retrieval_count"))
            item["targeted_rounds"] += _to_int(extra.get("targeted_retrieval_count"))
            item["retriever_invocations"] += 1
        elif log.get("node_name") == "writer":
            node_id = str(extra.get("node_id") or "").strip()
            if not node_id:
                summary = str(log.get("input_summary", ""))
                node_id = summary.split("|", 1)[0].strip()
            if not node_id:
                continue
            item = writer_by_node[node_id]
            mode = str(extra.get("mode", "initial")).strip().lower()
            item["writer_invocations"] += 1
            if mode == "rewrite":
                item["writer_rewrite_invocations"] += 1
            else:
                item["writer_initial_invocations"] += 1

    node_rewrite_counts = {
        str(node_id): _to_int(count)
        for node_id, count in dict(state.get("node_rewrite_counts", {}) or {}).items()
    }
    node_targeted_retrieval_counts = {
        str(node_id): _to_int(count)
        for node_id, count in dict(state.get("node_targeted_retrieval_counts", {}) or {}).items()
    }
    node_baseline_retrieval_counts = {
        str(node_id): _to_int(count)
        for node_id, count in dict(state.get("node_baseline_retrieval_counts", {}) or {}).items()
    }

    chapters = []
    for node in chapter_nodes:
        node_id = str(node.get("node_id", "")).strip()
        retrieval = dict(retrieval_by_node.get(node_id, {}))
        writer = dict(writer_by_node.get(node_id, {}))
        chapters.append(
            {
                "node_id": node_id,
                "title": title_by_id.get(node_id, node_id),
                "outline_question_count": len(list(node.get("open_questions", []) or [])),
                "retrieval": {
                    "retriever_invocations": _to_int(retrieval.get("retriever_invocations")),
                    "baseline_rounds": _to_int(
                        retrieval.get("baseline_rounds")
                        or node_baseline_retrieval_counts.get(node_id, 0)
                    ),
                    "targeted_rounds": _to_int(
                        retrieval.get("targeted_rounds")
                        or node_targeted_retrieval_counts.get(node_id, 0)
                    ),
                    "tavily_calls": _to_int(retrieval.get("tavily_calls")),
                    "pubmed_calls": _to_int(retrieval.get("pubmed_calls")),
                    "total_tool_calls": _to_int(retrieval.get("total_tool_calls")),
                },
                "writing": {
                    "writer_invocations": _to_int(writer.get("writer_invocations")),
                    "writer_initial_invocations": _to_int(
                        writer.get("writer_initial_invocations")
                    ),
                    "writer_rewrite_invocations": _to_int(
                        writer.get("writer_rewrite_invocations")
                    ),
                    "writer_external_tool_calls": _to_int(
                        writer.get("writer_external_tool_calls")
                    ),
                },
                "rewrite_triggers": node_rewrite_counts.get(node_id, 0),
                "targeted_retrieval_triggers": node_targeted_retrieval_counts.get(node_id, 0),
            }
        )

    return {
        "query": state.get("user_query", ""),
        "normalized_query": state.get("normalized_query", ""),
        "outline_question_count": outline_question_count,
        "outline_node_count": len(outline_nodes),
        "chapter_count": len(chapters),
        "chapters": chapters,
        "totals": {
            "retrieval_tool_calls": sum(
                item["retrieval"]["total_tool_calls"] for item in chapters
            ),
            "tavily_calls": sum(item["retrieval"]["tavily_calls"] for item in chapters),
            "pubmed_calls": sum(item["retrieval"]["pubmed_calls"] for item in chapters),
            "writer_invocations": sum(
                item["writing"]["writer_invocations"] for item in chapters
            ),
            "writer_external_tool_calls": sum(
                item["writing"]["writer_external_tool_calls"] for item in chapters
            ),
            "rewrite_triggers": sum(item["rewrite_triggers"] for item in chapters),
            "targeted_retrieval_triggers": sum(
                item["targeted_retrieval_triggers"] for item in chapters
            ),
        },
        "retrieval_usage_summary": state.get("retrieval_usage_summary", {}),
        "llm_calls_by_role": state.get("_llm_calls_by_role", {}),
        "outline_history": state.get("outline_history", []),
        "outline_history_artifacts": state.get("outline_history_artifacts", {}),
        "writer_token_usage_by_node": state.get("writer_token_usage_by_node", {}),
        "final_report_token_stats": state.get("final_report_token_stats", {}),
        "final_report_artifacts": state.get("final_report_artifacts", {}),
    }


def _write_stats_markdown(path: Path, stats: dict[str, Any]) -> None:
    lines = [
        "# Run Statistics",
        "",
        f"- Query: {stats['query']}",
        f"- Outline questions: {stats['outline_question_count']}",
        f"- Outline nodes: {stats['outline_node_count']}",
        f"- Chapter nodes counted: {stats['chapter_count']}",
        "",
        "## Totals",
        "",
    ]
    for key, value in stats["totals"].items():
        lines.append(f"- {key}: {value}")
    report_tokens = dict(stats.get("final_report_token_stats", {}) or {})
    total_tokens = dict(report_tokens.get("total", {}) or {})
    writer_generation = dict(report_tokens.get("writer_generation", {}) or {})
    if total_tokens:
        lines.extend(
            [
                "",
                "## Final Selected Writer Tokens",
                "",
                f"- selected_writer_tokens: {int(total_tokens.get('token_count', 0) or 0)}",
                f"- all_writer_completion_tokens: {int(writer_generation.get('all_writer_completion_tokens', 0) or 0)}",
                f"- discarded_writer_completion_tokens: {int(writer_generation.get('discarded_writer_completion_tokens', 0) or 0)}",
                f"- selected_nodes_with_usage: {int(total_tokens.get('selected_nodes_with_usage', 0) or 0)}",
                f"- selected_nodes_missing_usage: {int(total_tokens.get('selected_nodes_missing_usage', 0) or 0)}",
                f"- usage_coverage_ratio: {float(total_tokens.get('usage_coverage_ratio', 0) or 0):.6f}",
                f"- method: {total_tokens.get('method', 'unknown')}",
                "- scope: final selected Writer drafts only; postprocessor headings and references are excluded",
            ]
        )
    lines.extend(["", "## Per Chapter", ""])
    for chapter in stats["chapters"]:
        retrieval = chapter["retrieval"]
        writing = chapter["writing"]
        lines.extend(
            [
                f"### {chapter['node_id']} - {chapter['title']}",
                "",
                f"- outline_questions: {chapter['outline_question_count']}",
                f"- retrieval_tool_calls: {retrieval['total_tool_calls']} "
                f"(tavily={retrieval['tavily_calls']}, pubmed={retrieval['pubmed_calls']})",
                f"- retrieval_rounds: baseline={retrieval['baseline_rounds']}, "
                f"targeted={retrieval['targeted_rounds']}, invocations={retrieval['retriever_invocations']}",
                f"- writer_invocations: {writing['writer_invocations']} "
                f"(initial={writing['writer_initial_invocations']}, rewrite={writing['writer_rewrite_invocations']})",
                f"- writer_external_tool_calls: {writing['writer_external_tool_calls']}",
                f"- rewrite_triggers: {chapter['rewrite_triggers']}",
                f"- targeted_retrieval_triggers: {chapter['targeted_retrieval_triggers']}",
                "",
            ]
        )
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--provider", choices=["deepseek", "openrouter", "volcengine", "aliyun"])
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--timeout", type=int)
    parser.add_argument("--recursion-limit", type=int, default=100000)
    parser.add_argument("--resume-from", help="Resume from an incremental checkpoint_state.json file.")
    parser.add_argument("--language", default="auto", help="Report language: auto, zh, or en (common aliases accepted).")
    parser.add_argument("--output-dir")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--compact-outline", action="store_true", help="Enable local outline size limits for quick test runs only.")
    parser.add_argument("--save-retrieved-page-content", action="store_true", help="Save the exact extracted page text submitted to Reader/Distiller.")
    parser.add_argument("--max-tavily-calls-prewrite", type=int, help="Override the whole-report prewrite Tavily query budget for this run.")
    parser.add_argument("--pubmed-only", action="store_true", help="Use PubMed only and skip Tavily.")
    return parser.parse_args()



def _create_pubmed_only_registry(config) -> ToolRegistry:
    registry = ToolRegistry(verbose_console=config.verbose_console)
    pubmed_tool = PubMedSearchTool(
        api_key=config.ncbi_api_key,
        email=config.ncbi_email,
        tool=config.ncbi_tool,
        timeout=min(20, max(5, int(config.default.timeout))),
        verbose_console=config.verbose_console,
    )
    tavily_alias_tool = PubMedSearchTool(
        api_key=config.ncbi_api_key,
        email=config.ncbi_email,
        tool=config.ncbi_tool,
        timeout=min(20, max(5, int(config.default.timeout))),
        verbose_console=config.verbose_console,
    )
    tavily_alias_tool.name = "tavily_search"
    tavily_alias_tool.description = "PubMed-backed alias used when Tavily is disabled for this run."
    registry.register("tavily_search", tavily_alias_tool)
    registry.register("pubmed_search", pubmed_tool)
    registry.register("scholarly_search", pubmed_tool)
    registry.register("web_search", tavily_alias_tool)
    registry.register("pubmed", pubmed_tool)
    registry.register("citation_manager", CitationManager())
    registry.register("report_renderer", ReportRenderer())
    return registry
def main() -> int:
    args = parse_args()
    config = load_config(
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        verbose_console=True if args.verbose else None,
        compact_outline=True if args.compact_outline else None,
        save_retrieved_page_content=True if args.save_retrieved_page_content else None,
        max_tavily_calls_prewrite=args.max_tavily_calls_prewrite,
        )
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = (
        Path(args.output_dir)
        if args.output_dir
        else config.output_root / f"run-{timestamp}-{slugify(args.query, 24)}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    runtime = build_runtime(
        config=config,
        run_dir=run_dir,
        tool_registry=(_create_pubmed_only_registry(config) if args.pubmed_only else create_live_tool_registry(config)),
        )
    if config.verbose_console:
        print(
            "[RUN] "
            f"model={config.default.model} max_tokens={config.default.max_tokens} "
            f"request_timeout={config.default.timeout}s recursion_limit={args.recursion_limit} "
            f"tavily_budgets=outline:{config.max_tavily_calls_outline},"
            f"prewrite:{config.max_tavily_calls_prewrite},postwrite:{config.max_tavily_calls_postwrite} "
            f"tavily_results_per_query={config.tavily_results_per_query} "
            f"reader_max_concurrency={min(5, config.candidate_processing_concurrency)} "
            f"compact_outline={str(config.compact_outline).lower()} "
            f"save_retrieved_page_content={str(config.save_retrieved_page_content).lower()}",
            flush=True,
        )
    if args.resume_from:
        initial_state = json.loads(Path(args.resume_from).read_text(encoding="utf-8"))
        _prepare_resumed_output_language(
            initial_state, query=args.query, language=args.language
        )
        # Resume from research state, but refresh runtime-control/config snapshot
        # from this invocation so persisted artifacts describe the actual run.
        initial_state["provider_config"] = config.provider_snapshot()
        initial_state["max_retrieval_rounds"] = int(config.max_retrieval_rounds)
        initial_state["max_node_rewrites"] = int(config.max_node_rewrites)
        initial_state["max_node_no_admission_rounds"] = int(config.max_node_no_admission_rounds)
        initial_state["max_outline_refinement_rounds"] = int(config.max_outline_refinement_rounds)
        initial_state["compact_outline"] = bool(config.compact_outline)
        initial_state.setdefault("blocked_node_ids", [])
    else:
        output_language = resolve_output_language(args.query, args.language)
        initial_state = create_initial_state(
            user_query=args.query,
            provider_config=config.provider_snapshot(),
            max_retrieval_rounds=config.max_retrieval_rounds,
            max_node_rewrites=config.max_node_rewrites,
            max_node_no_admission_rounds=config.max_node_no_admission_rounds,
            max_outline_refinement_rounds=config.max_outline_refinement_rounds,
            compact_outline=bool(config.compact_outline),
            output_language=output_language,
        )
    if runtime.experiment is not None:
        runtime.experiment.start_task(
            user_query=str(initial_state.get("user_query", args.query)),
            model_config=config.provider_snapshot(),
            run_params={
                "recursion_limit": args.recursion_limit,
                "provider": config.default.provider,
                "model": config.default.model,
                "max_tokens": int(config.default.max_tokens),
                "request_timeout": int(config.default.timeout),
                "max_outline_refinement_rounds": int(config.max_outline_refinement_rounds),
                "outline_only": False,
                "compact_outline": bool(config.compact_outline),
                "save_retrieved_page_content": bool(config.save_retrieved_page_content),
                "tavily_results_per_query": int(config.tavily_results_per_query),
                "retriever_outline_query_min": None,
                "retriever_outline_query_max": None,
                "selecturl_selected_limit": None,
                "reader_max_concurrency": int(config.candidate_processing_concurrency),
                "pdf_hydration_enabled": False,
                "output_dir": str(run_dir.resolve()),
                "output_language": initial_state["output_language"],
                "pubmed_only": bool(args.pubmed_only),
                "max_tavily_calls_outline": config.max_tavily_calls_outline,
                "max_tavily_calls_prewrite": config.max_tavily_calls_prewrite,
                "max_tavily_calls_postwrite": config.max_tavily_calls_postwrite,
                "max_node_no_admission_rounds": config.max_node_no_admission_rounds,
            },
            output_dir=run_dir,
            resumed=bool(args.resume_from),
        )
    final_state = None
    try:
        final_state = build_graph(runtime).invoke(
            initial_state,
            config={
                "configurable": {"thread_id": run_dir.name},
                "recursion_limit": args.recursion_limit,
            },
            )
    except Exception as exc:
        if runtime.experiment is not None:
            runtime.experiment.end_task(final_status=classify_final_status(None, exception=exc), warnings=[str(exc)])
        raise
    if runtime.experiment is not None:
        runtime.experiment.end_task(
            final_status=classify_final_status(final_state),
            final_report_path=str((final_state.get("final_report_artifacts", {}) or {}).get("final_report", "")),
        )
    final_state["_llm_call_count"] = getattr(runtime.llm_service, "call_count", 0)
    final_state["_llm_calls_by_role"] = getattr(runtime.llm_service, "calls_by_role", {})
    final_state["_llm_max_output_token_budget"] = getattr(
        runtime.llm_service, "max_output_token_budget", 0
        )

    _write_outline_artifacts(run_dir, final_state)
    full_state_path = run_dir / "full_state.json"
    stats_json_path = run_dir / "run_stats.json"
    stats_md_path = run_dir / "run_stats.md"
    full_state_path.write_text(
        json.dumps(final_state, ensure_ascii=False, indent=2),
        encoding="utf-8",
        )
    stats = _build_stats(final_state)
    stats_json_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
        )
    _write_stats_markdown(stats_md_path, stats)

    print(f"Run directory: {run_dir.resolve()}")
    print(f"Final report: {final_state['final_report_artifacts'].get('final_report', '')}")
    print(f"Run summary: {final_state['final_report_artifacts'].get('run_summary', '')}")
    print(f"Final report metrics: {final_state['final_report_artifacts'].get('final_report_metrics', '')}")
    total_token_stats = (final_state.get("final_report_token_stats", {}) or {}).get("total", {})
    print(
        "Final selected Writer tokens: "
        f"{total_token_stats.get('token_count', 0)} "
        f"({total_token_stats.get('method', 'unknown')}; final-report approximation)"
    )
    print(f"Outline history: {(final_state.get('outline_history_artifacts', {}) or {}).get('manifest', '')}")
    print(f"Outline: {(run_dir / 'outline.md').resolve()}")
    print(f"Full state: {full_state_path.resolve()}")
    print(f"Run stats: {stats_md_path.resolve()}")
    print(f"Outline questions: {stats['outline_question_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




