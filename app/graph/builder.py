from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.config import AppConfig
from app.graph.nodes.analyst import run_analyst
from app.graph.nodes.background import run_background_researcher
from app.graph.nodes.planner import run_planner
from app.graph.nodes.postprocessor import run_postprocessor
from app.graph.nodes.retriever import run_retriever
from app.graph.nodes.writer import run_writer
from app.graph.state import ReportState
from app.llm.base import AbstractLLMService
from app.llm.factory import ProviderLLMService
from app.tools.registry import ToolRegistry, create_default_tool_registry
from app.utils.experiment import ExperimentRecorder, InstrumentedLLMService, InstrumentedToolRegistry


@dataclass(slots=True)
class GraphRuntime:
    config: AppConfig
    llm_service: AbstractLLMService
    tool_registry: ToolRegistry
    run_dir: Path
    experiment: ExperimentRecorder | None = None


def build_runtime(
    *,
    config: AppConfig,
    run_dir: Path,
    llm_service: AbstractLLMService | None = None,
    tool_registry: ToolRegistry | None = None,
) -> GraphRuntime:
    using_default_llm_service = llm_service is None
    base_llm_service = llm_service or ProviderLLMService(config)
    base_tool_registry = tool_registry or create_default_tool_registry()
    experiment = None
    if bool(getattr(config, "experiment_logging_enabled", True)):
        experiment = ExperimentRecorder(
            run_dir=run_dir,
            enabled=True,
            price_snapshot_path=getattr(config, "model_price_snapshot_path", None),
        )
        if using_default_llm_service:
            base_llm_service = InstrumentedLLMService(base_llm_service, experiment, config)
        else:
            experiment.warn("llm_instrumentation", "Custom llm_service was supplied; LLM usage is not wrapped to preserve caller type expectations.")
        base_tool_registry = InstrumentedToolRegistry(base_tool_registry, experiment)
    return GraphRuntime(
        config=config,
        llm_service=base_llm_service,
        tool_registry=base_tool_registry,
        run_dir=run_dir,
        experiment=experiment,
    )


def _run_experiment_node(
    node_name: str,
    state: ReportState,
    runtime: GraphRuntime,
    operation: Callable[[ReportState, GraphRuntime], dict],
) -> dict:
    if runtime.experiment is None:
        return operation(state, runtime)
    state_before = dict(state)
    with runtime.experiment.stage(node_name=node_name, state=state_before) as stage_id:
        try:
            updates = operation(state, runtime)
        except Exception as exc:
            runtime.experiment.finish_stage(
                stage_id=stage_id,
                status="error",
                state_before=state_before,
                state_after=None,
                error=str(exc),
            )
            raise
        merged_state = {**state_before, **updates}
        runtime.experiment.finish_stage(
            stage_id=stage_id,
            status="ok",
            state_before=state_before,
            state_after=merged_state,
        )
        return updates

def _outline_complete(state: ReportState) -> bool:
    # Both passed/accepted (locked) and recovery-exhausted (blocked) nodes are
    # terminal for orchestration. Their quality status remains distinct.
    terminal_node_ids = set(state.get("locked_node_ids", [])) | set(state.get("blocked_node_ids", []))
    executable_node_ids = {
        node["node_id"]
        for node in state["outline_nodes"]
        if bool(node.get("is_leaf", True))
    }
    if executable_node_ids:
        return executable_node_ids.issubset(terminal_node_ids)

    return False


def _current_node_contract(state: ReportState) -> dict:
    current_node_id = state["current_node_id"]
    if not current_node_id:
        return {}
    return state["section_contracts"].get(current_node_id, {})


def _current_node_prewrite_completed(state: ReportState) -> bool:
    contract = _current_node_contract(state)
    return bool(contract.get("prewrite_completed", False))


def _current_node_prewrite_needs_baseline_retrieval(state: ReportState) -> bool:
    contract = _current_node_contract(state)
    return bool(contract.get("prewrite_needs_baseline_retrieval", False))


def _current_node_prewrite_ready_to_write(state: ReportState) -> bool:
    contract = _current_node_contract(state)
    return (
        bool(contract.get("prewrite_ready_to_write", False))
        and bool(str(contract.get("section_brief", "")).strip())
        and not bool(contract.get("prewrite_needs_baseline_retrieval", False))
    )


def _current_node_has_draft(state: ReportState) -> bool:
    current_node_id = state["current_node_id"]
    return bool(
        current_node_id
        and str(state["draft_sections"].get(current_node_id, "")).strip()
    )


def _current_node_postwrite_verdict(state: ReportState) -> str:
    current_node_id = state["current_node_id"]
    if not current_node_id:
        return "pending"
    contract = state["section_contracts"].get(current_node_id, {})
    verdict = str(contract.get("postwrite_verdict", "pending")).strip().lower()
    if verdict in {"pass", "fail", "invalid"}:
        return verdict
    return "pending"


def _current_node_recovery_action(state: ReportState) -> str:
    current_node_id = state["current_node_id"]
    if not current_node_id:
        return "none"
    contract = state["section_contracts"].get(current_node_id, {})
    action = str(contract.get("recovery_action", "none")).strip().lower()
    if action in {"rewrite", "targeted_retrieval", "blocked"}:
        return action
    return "none"


def _current_node_is_blocked(state: ReportState) -> bool:
    current_node_id = state["current_node_id"]
    if not current_node_id:
        return False
    return state["node_status"].get(current_node_id) == "blocked"


def _current_node_is_rewrite_ready(state: ReportState) -> bool:
    current_node_id = state["current_node_id"]
    if not current_node_id:
        return False
    return (
        bool(str(state["draft_sections"].get(current_node_id, "")).strip())
        and state["node_status"].get(current_node_id) == "write_ready"
    )


def _targeted_retrieval_is_pending(state: ReportState) -> bool:
    current_node_id = state["current_node_id"]
    if not current_node_id:
        return False
    return bool(state.get("targeted_retrieval_pending")) and state.get("current_retrieval_mode") == "targeted"


def _current_node_is_targeted_refresh_ready(state: ReportState) -> bool:
    current_node_id = state["current_node_id"]
    if not current_node_id:
        return False
    return (
        not state.get("targeted_retrieval_pending")
        and state.get("current_retrieval_mode") == "targeted"
        and bool(str(state["draft_sections"].get(current_node_id, "")).strip())
        and _current_node_postwrite_verdict(state) == "pending"
    )


def _route_after_planner(state: ReportState) -> str:
    # Planner owns the orchestration state and decides whether to continue research or advance the next section draft.
    if not bool(state.get("outline_ready", False)):
        outline_status = str(state.get("outline_refinement_status", "needs_retrieval")).strip().lower()
        if outline_status == "blocked":
            return "postprocessor"
        if outline_status == "needs_review":
            return "analyst"
        return "retriever"
    if _outline_complete(state):
        return "postprocessor"
    if state["outline_nodes"] and not state["current_node_id"]:
        raise ValueError("planner did not select a current_node_id before routing.")
    recovery_action = _current_node_recovery_action(state)
    if recovery_action == "targeted_retrieval":
        if _targeted_retrieval_is_pending(state):
            return "retriever"
        if _current_node_is_targeted_refresh_ready(state):
            if not _current_node_prewrite_completed(state):
                return "analyst"
            if _current_node_prewrite_needs_baseline_retrieval(state):
                return "retriever"
            if _current_node_prewrite_ready_to_write(state):
                return "writer"
            return "postprocessor"
    if recovery_action == "rewrite" and _current_node_is_rewrite_ready(state):
        return "writer"
    if recovery_action == "blocked" and _current_node_is_blocked(state):
        return "postprocessor"
    if _current_node_has_draft(state):
        current_node_id = state["current_node_id"]
        verdict = _current_node_postwrite_verdict(state)
        if verdict == "pending":
            return "analyst"
        if verdict in {"fail", "invalid"}:
            return "postprocessor"
        raise ValueError(f"planner kept current node '{current_node_id}' active after postwrite passed.")
    if not _current_node_prewrite_completed(state):
        return "analyst"
    if _current_node_prewrite_needs_baseline_retrieval(state):
        return "retriever"
    if _current_node_prewrite_ready_to_write(state):
        return "writer"
    return "analyst"


def build_graph(runtime: GraphRuntime):
    graph = StateGraph(ReportState)
    graph.add_node("background_researcher", lambda state: _run_experiment_node("background_researcher", state, runtime, run_background_researcher))
    graph.add_node("planner", lambda state: _run_experiment_node("planner", state, runtime, run_planner))
    graph.add_node("retriever", lambda state: _run_experiment_node("retriever", state, runtime, run_retriever))
    graph.add_node("analyst", lambda state: _run_experiment_node("analyst", state, runtime, run_analyst))
    graph.add_node("writer", lambda state: _run_experiment_node("writer", state, runtime, run_writer))
    graph.add_node("postprocessor", lambda state: _run_experiment_node("postprocessor", state, runtime, run_postprocessor))

    graph.add_edge(START, "background_researcher")
    graph.add_edge("background_researcher", "planner")
    graph.add_conditional_edges(
        "planner",
        _route_after_planner,
        {
            "retriever": "retriever",
            "analyst": "analyst",
            "writer": "writer",
            "postprocessor": "postprocessor",
        },
    )
    graph.add_edge("retriever", "planner")
    graph.add_edge("analyst", "planner")
    graph.add_edge("writer", "analyst")
    graph.add_edge("postprocessor", END)
    return graph.compile(checkpointer=MemorySaver())


def _route_after_outline_planner(state: ReportState) -> str:
    if bool(state.get("outline_ready", False)):
        return "end"
    outline_status = str(state.get("outline_refinement_status", "needs_retrieval")).strip().lower()
    if outline_status == "blocked":
        return "end"
    if outline_status == "needs_review":
        return "analyst"
    return "retriever"


def build_outline_graph(runtime: GraphRuntime):
    """Compile the evidence-backed outline phase without entering drafting."""
    graph = StateGraph(ReportState)
    graph.add_node("background_researcher", lambda state: _run_experiment_node("background_researcher", state, runtime, run_background_researcher))
    graph.add_node("planner", lambda state: _run_experiment_node("planner", state, runtime, run_planner))
    graph.add_node("retriever", lambda state: _run_experiment_node("retriever", state, runtime, run_retriever))
    graph.add_node("analyst", lambda state: _run_experiment_node("analyst", state, runtime, run_analyst))

    graph.add_edge(START, "background_researcher")
    graph.add_edge("background_researcher", "planner")
    graph.add_conditional_edges(
        "planner",
        _route_after_outline_planner,
        {"retriever": "retriever", "analyst": "analyst", "end": END},
    )
    graph.add_edge("retriever", "planner")
    graph.add_edge("analyst", "planner")
    return graph.compile(checkpointer=MemorySaver())
