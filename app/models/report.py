from __future__ import annotations

from pydantic import BaseModel, Field


class RunArtifactIndex(BaseModel):
    final_report: str
    run_summary: str
    evidence_registry: str
    final_report_metrics: str = ""
    outline_history_manifest: str = ""


class BlueprintSection(BaseModel):
    node_id: str
    title: str
    responsibility: str = ""
    execution_node_ids: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    boundary_notes: list[str] = Field(default_factory=list)


class ReportBlueprint(BaseModel):
    report_title: str = ""
    global_thesis: str = ""
    report_spine: str = ""
    top_level_sections: list[BlueprintSection] = Field(default_factory=list)
    scope_guardrails: list[str] = Field(default_factory=list)
    style_constraints: list[str] = Field(default_factory=list)
    node_titles: dict[str, str] = Field(default_factory=dict)
    node_goals: dict[str, str] = Field(default_factory=dict)
    node_evidence_scopes: dict[str, str] = Field(default_factory=dict)
    node_out_of_scope: dict[str, list[str]] = Field(default_factory=dict)
    node_anti_overlap: dict[str, list[str]] = Field(default_factory=dict)
    node_boundary_notes: dict[str, list[str]] = Field(default_factory=dict)
    node_must_answer_questions: dict[str, list[str]] = Field(default_factory=dict)
    node_search_goals: dict[str, list[str]] = Field(default_factory=dict)
    node_dependencies: dict[str, list[str]] = Field(default_factory=dict)
    node_evidence_ids: dict[str, list[str]] = Field(default_factory=dict)


class EvidenceMasterLedger(BaseModel):
    registry_key: str = "evidence_registry"
    registry_semantics: str = "global_master_registry"
    master_source_ids: list[str] = Field(default_factory=list)
    node_allowed_evidence_ids: dict[str, list[str]] = Field(default_factory=dict)
    node_search_goal_evidence_map: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    node_used_evidence_ids: dict[str, list[str]] = Field(default_factory=dict)
    global_used_source_ids: list[str] = Field(default_factory=list)
    node_citation_trace: dict[str, list[str]] = Field(default_factory=dict)
