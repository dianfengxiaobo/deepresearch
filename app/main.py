from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from app.config import load_config
from app.graph.builder import build_graph, build_outline_graph, build_runtime
from app.graph.state import create_initial_state
from app.utils.incremental_artifacts import write_outline_snapshot
from app.tools.registry import create_live_tool_registry
from app.utils.ids import slugify
from app.utils.experiment import classify_final_status
from app.utils.language import normalize_language_option, resolve_output_language


def _prepare_resumed_output_language(
    state: dict, *, query: str, language: object = "auto"
) -> str:
    saved_language = normalize_language_option(state.get("output_language"))
    if saved_language in {"zh", "en"}:
        state["output_language"] = saved_language
    else:
        state["output_language"] = resolve_output_language(
            str(state.get("user_query", query)), language
        )
    return state["output_language"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the multi-agent deep research report graph.")
    parser.add_argument("query", help="Research question to investigate.")
    parser.add_argument("--provider", choices=["deepseek", "openrouter", "volcengine", "aliyun"], help="Default LLM provider.")
    parser.add_argument("--model", help="Default model name.")
    parser.add_argument("--temperature", type=float, help="Default temperature.")
    parser.add_argument("--max-tokens", type=int, help="Default max tokens.")
    parser.add_argument("--timeout", type=int, help="Default request timeout in seconds.")
    parser.add_argument("--recursion-limit", type=int, default=100000, help="LangGraph recursion hard limit.")
    parser.add_argument("--resume-from", help="Resume from an incremental checkpoint_state.json file.")
    parser.add_argument("--language", default="auto", help="Report language: auto, zh, or en (common aliases accepted).")
    parser.add_argument("--output-dir", help="Optional output directory. Defaults to artifacts/run-<timestamp>.")
    parser.add_argument("--verbose", action="store_true", help="Enable concise real-time console logs.")
    parser.add_argument("--compact-outline", action="store_true", help="Enable local outline size limits for quick test runs only.")
    parser.add_argument("--save-retrieved-page-content", action="store_true", help="Save the exact extracted page text submitted to Reader/Distiller.")
    parser.add_argument(
        "--outline-only",
        action="store_true",
        help="Stop after the evidence-backed outline passes review or becomes blocked.",
        )
    return parser.parse_args()


def _write_outline_artifacts(run_dir: Path, state: dict) -> dict[str, str]:
    write_outline_snapshot(run_dir, state)
    return {
        "outline": str((run_dir / "outline.md").resolve()),
        "outline_state": str((run_dir / "outline_state.json").resolve()),
        "evidence_registry": str((run_dir / "evidence_registry.json").resolve()),
    }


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
    )
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    default_run_dir = config.output_root / f"run-{timestamp}-{slugify(args.query, 24)}"
    run_dir = Path(args.output_dir) if args.output_dir else default_run_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    runtime = build_runtime(
        config=config,
        run_dir=run_dir,
        tool_registry=create_live_tool_registry(config),
    )
    graph = build_outline_graph(runtime) if args.outline_only else build_graph(runtime)
    if config.verbose_console:
        role_models = ", ".join(
            f"{role}={settings.model}"
            for role, settings in sorted(config.role_overrides.items())
        ) or "none"
        print(
            "[RUN] "
            f"model={config.default.model} max_tokens={config.default.max_tokens} "
            f"request_timeout={config.default.timeout}s recursion_limit={args.recursion_limit} "
            f"tavily_budgets=outline:{config.max_tavily_calls_outline},"
            f"prewrite:{config.max_tavily_calls_prewrite},postwrite:{config.max_tavily_calls_postwrite} "
            f"tavily_results_per_query={config.tavily_results_per_query} "
            f"reader_max_concurrency={min(5, config.candidate_processing_concurrency)} "
            f"compact_outline={str(config.compact_outline).lower()} "
            f"save_retrieved_page_content={str(config.save_retrieved_page_content).lower()} "
            f"role_overrides={role_models}",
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
                "outline_only": bool(args.outline_only),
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
        final_state = graph.invoke(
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

    if args.outline_only:
        outline_artifacts = _write_outline_artifacts(run_dir, final_state)
        print(f"Run directory: {run_dir.resolve()}")
        print(f"Outline: {outline_artifacts['outline']}")
        print(f"Outline state: {outline_artifacts['outline_state']}")
        print(f"Evidence registry: {outline_artifacts['evidence_registry']}")
        print(
            "Outline result: "
            f"status={final_state.get('outline_refinement_status', 'unknown')} "
            f"action={final_state.get('outline_planner_action', 'unknown')} "
            f"verdict={final_state.get('outline_review_verdict', 'unknown')} "
            f"evidence={len(final_state.get('evidence_registry', []))}"
        )
        return 0 if bool(final_state.get("outline_ready", False)) else 2

    print(f"Run directory: {run_dir.resolve()}")
    print(f"Final report: {final_state['final_report_artifacts'].get('final_report', '')}")
    print(f"Run summary: {final_state['final_report_artifacts'].get('run_summary', '')}")
    print(f"Evidence registry: {final_state['final_report_artifacts'].get('evidence_registry', '')}")
    print(f"Final report metrics: {final_state['final_report_artifacts'].get('final_report_metrics', '')}")
    token_stats = final_state.get("final_report_token_stats", {}) or {}
    total_token_stats = token_stats.get("total", {}) or {}
    print(
        "Final selected Writer tokens: "
        f"{total_token_stats.get('token_count', 0)} "
        f"({total_token_stats.get('method', 'unknown')}; final-report approximation)"
    )
    print(f"Outline history: {(final_state.get('outline_history_artifacts', {}) or {}).get('manifest', '')}")
    if config.verbose_console:
        usage = final_state.get("retrieval_usage_summary", {})
        llm_call_count = getattr(runtime.llm_service, "call_count", "unknown")
        llm_token_budget = getattr(runtime.llm_service, "max_output_token_budget", "unknown")
        llm_calls_by_role = getattr(runtime.llm_service, "calls_by_role", {})
        print(
            "[RUN-END] "
            f"llm_calls={llm_call_count} max_output_token_budget={llm_token_budget} "
            f"llm_calls_by_role={llm_calls_by_role} "
            f"tavily_calls={usage.get('tavily_call_count', usage.get('jina_call_count', 0))} "
            f"pubmed_calls={usage.get('pubmed_call_count', 0)} "
            f"evidence={len(final_state.get('evidence_registry', []))} "
            f"drafts={len(final_state.get('draft_sections', {}))}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
