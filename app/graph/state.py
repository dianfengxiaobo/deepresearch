from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, TypedDict

from app.utils.language import OutputLanguage


NodeStatus = Literal["collecting", "write_ready", "drafted", "needs_deepen", "blocked", "locked"]
PostwriteVerdict = Literal["pending", "pass", "fail", "invalid"]
PostwriteFailureType = Literal["none", "writing", "evidence", "mixed", "unresolved", "unclear"]
RecoveryAction = Literal["none", "rewrite", "targeted_retrieval", "blocked"]
RetrievalMode = Literal["baseline", "targeted", "outline_global"]
OutlineReviewVerdict = Literal["pending", "pass", "revise", "fail"]
OutlinePlannerAction = Literal["search", "review", "finalize"]
OutlineRefinementStatus = Literal["needs_retrieval", "needs_review", "ready", "blocked"]
OutlineIssueType = Literal[
    "topic_drift", "missing_dimension", "invalid_hierarchy", "non_executable_question",
    "overlap", "evidence_warning", "admission_failure", "authority_gap",
    "section_coverage_gap", "title_contract", "other"
]


class BlueprintSectionState(TypedDict):
    node_id: str
    title: str
    responsibility: str
    execution_node_ids: list[str]
    dependencies: list[str]
    boundary_notes: list[str]


class ReportBlueprintState(TypedDict):
    report_title: str
    global_thesis: str
    report_spine: str
    top_level_sections: list[BlueprintSectionState]
    scope_guardrails: list[str]
    style_constraints: list[str]
    node_titles: dict[str, str]
    node_goals: dict[str, str]
    node_evidence_scopes: dict[str, str]
    node_out_of_scope: dict[str, list[str]]
    node_anti_overlap: dict[str, list[str]]
    node_boundary_notes: dict[str, list[str]]
    node_must_answer_questions: dict[str, list[str]]
    node_search_goals: dict[str, list[str]]
    node_dependencies: dict[str, list[str]]
    node_evidence_ids: dict[str, list[str]]


class EvidenceMasterLedgerState(TypedDict):
    registry_key: str
    registry_semantics: str
    master_source_ids: list[str]
    node_allowed_evidence_ids: dict[str, list[str]]
    node_search_goal_evidence_map: dict[str, dict[str, list[str]]]
    node_used_evidence_ids: dict[str, list[str]]
    global_used_source_ids: list[str]
    node_citation_trace: dict[str, list[str]]


class RetrievalUsageSummaryState(TypedDict):
    tavily_call_count: int
    jina_call_count: int
    pubmed_call_count: int
    outline_tavily_call_count: int
    prewrite_tavily_call_count: int
    postwrite_tavily_call_count: int
    outline_global_retrieval_count: int
    baseline_retrieval_count: int
    targeted_retrieval_count: int


class RetrievalDiagnosticState(TypedDict):
    retrieval_mode: str
    node_id: str
    path: str
    tool_calls: list[str]
    tool_errors: list[str]
    candidate_count: int
    selected_candidate_ids: list[str]
    candidate_records: list[dict[str, Any]]
    admission_reviews: list[dict[str, str]]
    needs_reader: list[dict[str, str]]
    final_json_error: str
    search_results_count: int
    search_result_candidate_count: int
    selected_url_count: int
    selected_valid_id_count: int
    pdf_skipped_count: int
    extraction_started_count: int
    extraction_succeeded_count: int
    extract_failed_count: int
    page_read_count: int
    reader_completed_count: int
    evidence_admitted_count: int
    query_count: int
    raw_url_count: int
    unique_candidate_count: int
    reader_success_count: int
    admitted_source_count: int
    evidence_excerpt_count: int
    source_yield: float
    selecturl_precision: float
    reader_precision: float
    evidence_density: float
    outline_tavily_remaining_before_batch: int
    query_history_records: list[dict[str, Any]]
    selecturl_schema_failure: bool
    phase_status: str
    selection_outcome: str
    duplicate_query_skip_count: int
    duplicate_candidate_url_count: int
    previously_visited_candidate_url_count: int
    url_selector_mode: str
    url_selector_selected_count: int
    url_selector_limit: int
    search_results_per_query: int
    outline_target_ids: list[str]
    outline_target_query_counts: dict[str, int]
    covered_outline_target_ids: list[str]
    uncovered_outline_target_ids: list[str]
    outline_coverage_ratio: float
    reasons: list[str]


class OutlineNode(TypedDict):
    node_id: str
    title: str
    goal: str
    parent_id: str | None
    children_ids: list[str]
    depth: int
    order: int
    is_leaf: bool
    evidence_scope: Literal["local", "global"]
    search_goals: list[str]
    dependencies: list[str]
    out_of_scope: list[str]
    anti_overlap: list[str]
    boundary_notes: list[str]
    status: NodeStatus
    bound_evidence_ids: list[str]
    open_questions: list[str]
    coverage_score: float
    revision_count: int


class SectionContract(TypedDict):
    node_id: str
    section_title: str
    section_goal: str
    evidence_scope: Literal["local", "global"]
    search_goals: list[str]
    must_answer_questions: list[str]
    dependencies: list[str]
    out_of_scope: list[str]
    anti_overlap: list[str]
    boundary_notes: list[str]
    allowed_evidence_ids: list[str]
    selected_evidence_ids: list[str]
    last_written_selected_evidence_ids: list[str]
    targeted_rewrite_required: bool
    section_brief: str
    retrieval_brief: str
    prewrite_completed: bool
    prewrite_ready_to_write: bool
    prewrite_needs_baseline_retrieval: bool
    evidence_limited: bool
    missing_inline_citations: bool
    critical_quality_issues: list[str]
    postwrite_verdict: PostwriteVerdict
    postwrite_note: str
    postwrite_failure_type: PostwriteFailureType
    recovery_action: RecoveryAction
    global_scope_update: str
    global_scope_update_applied: bool


class ReportState(TypedDict):
    user_query: str
    output_language: OutputLanguage
    research_current_date: str
    research_current_year: int
    normalized_query: str
    background_notes: str
    background_keywords: list[str]
    # Background priors used by the planner to seed the dynamic outline.
    domain_terms: list[str]
    likely_dimensions: list[str]
    research_risks: list[str]
    research_plan: str
    outline_version: int
    outline_history: list[dict[str, Any]]
    outline_history_artifacts: dict[str, str]
    outline_nodes: list[OutlineNode]
    root_node_ids: list[str]
    leaf_node_ids: list[str]
    report_blueprint: ReportBlueprintState
    outline_refinement_status: OutlineRefinementStatus
    # Counts completed research-update cycles, not raw Planner rewrites.
    # One cycle is settled only after an actual outline-global retrieval
    # (query_count > 0), Planner evidence absorption, Analyst review, and any
    # necessary Planner revision that produces the round's final outline.
    outline_iteration_count: int
    max_outline_refinement_rounds: int
    outline_retrieval_round_pending: bool
    outline_retrieval_round_query_count: int
    compact_outline: bool
    outline_review_verdict: OutlineReviewVerdict
    outline_planner_action: OutlinePlannerAction
    outline_review_raw: str
    outline_last_new_evidence_ids: list[str]
    outline_review_notes: str
    outline_review_gaps: list[str]
    outline_review_overlaps: list[str]
    outline_review_warnings: list[str]
    outline_refinement_focus: list[str]
    outline_issue_types: list[OutlineIssueType]
    applied_outline_patches: list[dict[str, str]]
    outline_patch_why_not_applied: str
    outline_ready: bool
    global_seed_evidence_ids: list[str]
    outline_target_attempt_counts: dict[str, int]
    outline_target_evidence_map: dict[str, list[str]]
    outline_evidence_binding_candidates: dict[str, list[str]]
    current_node_id: str | None
    node_status: dict[str, NodeStatus]
    node_rewrite_counts: dict[str, int]
    node_targeted_retrieval_counts: dict[str, int]
    node_targeted_zero_query_streaks: dict[str, int]
    node_postwrite_recovery_no_new_evidence_streaks: dict[str, int]
    node_baseline_retrieval_counts: dict[str, int]
    node_no_admission_counts: dict[str, int]
    node_retrieval_memory: dict[str, dict[str, Any]]
    node_evidence_map: dict[str, list[str]]
    section_contracts: dict[str, SectionContract]
    node_review_notes: dict[str, str]
    node_open_questions: dict[str, list[str]]
    locked_node_ids: list[str]
    blocked_node_ids: list[str]
    retrieval_queries: list[str]
    retrieval_usage_summary: RetrievalUsageSummaryState
    retrieval_diagnostics: list[RetrievalDiagnosticState]
    evidence_registry: list[dict[str, Any]]
    evidence_master_ledger: EvidenceMasterLedgerState
    node_used_evidence_ids: dict[str, list[str]]
    global_used_source_ids: list[str]
    node_citation_trace: dict[str, list[str]]
    citation_validation_errors: list[str]
    evidence_usage_summary: dict[str, Any]
    final_reference_source_ids: list[str]
    citation_numbering_map: dict[str, int]
    evidence_gaps: list[str]
    # Drafts are stored by outline node_id so planner can lock nodes one at a time.
    draft_sections: dict[str, str]
    writer_token_usage_by_node: dict[str, list[dict[str, Any]]]
    final_markdown: str
    final_report_artifacts: dict[str, str]
    final_report_token_stats: dict[str, Any]
    run_logs: list[dict[str, Any]]
    provider_config: dict[str, Any]
    iteration_count: int
    max_retrieval_rounds: int
    max_node_rewrites: int
    max_node_no_admission_rounds: int
    current_retrieval_mode: RetrievalMode
    targeted_retrieval_pending: bool


def create_initial_state(
    user_query: str,
    provider_config: dict[str, Any],
    max_retrieval_rounds: int,
    max_node_rewrites: int = 2,
    max_node_no_admission_rounds: int = 1,
    max_outline_refinement_rounds: int = 5,
    compact_outline: bool = False,
    output_language: OutputLanguage = "zh",
) -> ReportState:
    research_now = datetime.now().astimezone()
    return ReportState(
        user_query=user_query,
        output_language=output_language,
        research_current_date=research_now.date().isoformat(),
        research_current_year=research_now.year,
        normalized_query=user_query,
        background_notes="",
        background_keywords=[],
        domain_terms=[],
        likely_dimensions=[],
        research_risks=[],
        research_plan="",
        outline_version=0,
        outline_history=[],
        outline_history_artifacts={},
        outline_nodes=[],
        root_node_ids=[],
        leaf_node_ids=[],
        report_blueprint={
            "report_title": "",
            "global_thesis": "",
            "report_spine": "",
            "top_level_sections": [],
            "scope_guardrails": [],
            "style_constraints": [],
            "node_titles": {},
            "node_goals": {},
            "node_evidence_scopes": {},
            "node_out_of_scope": {},
            "node_anti_overlap": {},
            "node_boundary_notes": {},
            "node_must_answer_questions": {},
            "node_search_goals": {},
            "node_dependencies": {},
            "node_evidence_ids": {},
        },
        outline_refinement_status="needs_retrieval",
        outline_iteration_count=0,
        max_outline_refinement_rounds=max_outline_refinement_rounds,
        outline_retrieval_round_pending=False,
        outline_retrieval_round_query_count=0,
        compact_outline=bool(compact_outline),
        outline_review_verdict="pending",
        outline_planner_action="search",
        outline_review_raw="",
        outline_last_new_evidence_ids=[],
        outline_review_notes="",
        outline_review_gaps=[],
        outline_review_overlaps=[],
        outline_review_warnings=[],
        outline_refinement_focus=[],
        outline_issue_types=[],
        applied_outline_patches=[],
        outline_patch_why_not_applied="",
        outline_ready=False,
        global_seed_evidence_ids=[],
        outline_target_attempt_counts={},
        outline_target_evidence_map={},
        outline_evidence_binding_candidates={},
        current_node_id=None,
        node_status={},
        node_rewrite_counts={},
        node_targeted_retrieval_counts={},
        node_targeted_zero_query_streaks={},
        node_postwrite_recovery_no_new_evidence_streaks={},
        node_baseline_retrieval_counts={},
        node_no_admission_counts={},
        node_retrieval_memory={},
        node_evidence_map={},
        section_contracts={},
        node_review_notes={},
        node_open_questions={},
        locked_node_ids=[],
        blocked_node_ids=[],
        retrieval_queries=[],
        retrieval_usage_summary={
            "tavily_call_count": 0,
            "jina_call_count": 0,
            "pubmed_call_count": 0,
            "outline_tavily_call_count": 0,
            "prewrite_tavily_call_count": 0,
            "postwrite_tavily_call_count": 0,
            "outline_global_retrieval_count": 0,
            "baseline_retrieval_count": 0,
            "targeted_retrieval_count": 0,
        },
        retrieval_diagnostics=[],
        evidence_registry=[],
        evidence_master_ledger={
            "registry_key": "evidence_registry",
            "registry_semantics": "global_master_registry",
            "master_source_ids": [],
            "node_allowed_evidence_ids": {},
            "node_search_goal_evidence_map": {},
            "node_used_evidence_ids": {},
            "global_used_source_ids": [],
            "node_citation_trace": {},
        },
        node_used_evidence_ids={},
        global_used_source_ids=[],
        node_citation_trace={},
        citation_validation_errors=[],
        evidence_usage_summary={},
        final_reference_source_ids=[],
        citation_numbering_map={},
        evidence_gaps=[],
        draft_sections={},
        writer_token_usage_by_node={},
        final_markdown="",
        final_report_artifacts={},
        final_report_token_stats={},
        run_logs=[],
        provider_config=provider_config,
        iteration_count=0,
        max_retrieval_rounds=max_retrieval_rounds,
        max_node_rewrites=max_node_rewrites,
        max_node_no_admission_rounds=max_node_no_admission_rounds,
        current_retrieval_mode="baseline",
        targeted_retrieval_pending=False,
    )
