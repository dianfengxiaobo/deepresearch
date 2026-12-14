from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from app.models.evidence import EvidenceRegistry
from app.utils.incremental_artifacts import persist_incremental_state
from app.utils.language import state_output_language
from app.utils.logging import build_node_log
from app.utils.token_count import append_writer_usage_record
from app.utils.text import (
    compact_markdown_body,
    format_evidence_cards,
    load_prompt,
    unique_preserve_order,
)

if TYPE_CHECKING:
    from app.graph.builder import GraphRuntime
    from app.graph.state import ReportState


def _verbose_print(runtime: "GraphRuntime", message: str) -> None:
    if runtime.config.verbose_console:
        print(message, flush=True)


def _fallback_section_body(
    *,
    section_title: str,
    section_goal: str,
    relevant_cards: list[dict],
    section_brief: str,
    review_note: str,
    language: str = "zh",
) -> str:
    """Return the existing minimal fallback in the task language."""
    del review_note
    focus = section_brief.strip() or section_goal.strip() or section_title.strip()
    focus = focus.rstrip("。；; ")
    source_ids = [str(card.get("source_id", "")).strip() for card in relevant_cards[:2]]
    source_ids = [source_id for source_id in source_ids if source_id]
    citation = f"[{','.join(source_ids)}]" if source_ids else ""
    if language == "en" and citation:
        evidence_statement = (
            f"Available public information supports a preliminary account of some core facts{citation}, "
            "but the conclusions must remain limited to disclosed information and comparable definitions."
        )
    elif language == "en":
        evidence_statement = (
            "Currently verifiable material is insufficient for a complete assessment, so this section retains only the research scope and principal limitations "
            "and does not extend unsupported figures, comparisons, or causal conclusions."
        )
    elif citation:
        evidence_statement = (
            f"现有公开资料能够支持对部分核心事实的初步说明{citation}，"
            "但结论仍应限定在已披露信息和可比口径范围内。"
        )
    else:
        evidence_statement = (
            "目前可核查资料不足以支持完整判断，因此这里只保留研究范围和主要限制，"
            "不延伸缺少直接依据的数值、比较或因果结论。"
        )
    if language == "en":
        return f"This section examines {focus.rstrip('.')} . {evidence_statement}".replace(" .", ".")
    return f"本节围绕{focus}展开。{evidence_statement}"


def _strip_raw_urls(text: str) -> str:
    return re.sub(r"https?://\S+", "", text).strip()


def _strip_source_footer_lines(text: str) -> str:
    """Remove source-list footers that postprocessing would discard anyway."""
    kept_lines = [
        line
        for line in str(text).splitlines()
        if not re.match(
            r"^(?:Key supporting sources|Supporting sources|Sources used)\s*:",
            line.strip(),
            flags=re.IGNORECASE,
        )
    ]
    return "\n".join(kept_lines).strip()


def _get_current_node(state: "ReportState") -> dict:
    node_id = state["current_node_id"]
    if not node_id:
        raise ValueError("writer requires current_node_id to draft a section.")
    for node in state["outline_nodes"]:
        if node["node_id"] == node_id:
            return node
    raise ValueError(f"writer could not find outline node '{node_id}'.")


def _sanitize_evidence_scope(value: object) -> str:
    normalized = str(value or "").strip().lower()
    return normalized if normalized in {"local", "global"} else "local"


def _resolve_allowed_evidence_ids(state: "ReportState", node_id: str, section_contract: dict) -> list[str]:
    evidence_scope = _sanitize_evidence_scope(section_contract.get("evidence_scope"))
    if evidence_scope == "global":
        return unique_preserve_order(
            str(entry.get("source_id", "")).strip().upper()
            for entry in state.get("evidence_registry", [])
            if str(entry.get("source_id", "")).strip()
        )
    ledger_allowed = [
        str(source_id).strip().upper()
        for source_id in (state.get("evidence_master_ledger", {}).get("node_allowed_evidence_ids", {}) or {}).get(node_id, [])
        if str(source_id).strip()
    ]
    contract_allowed = [
        str(source_id).strip().upper()
        for source_id in section_contract.get("allowed_evidence_ids", [])
        if str(source_id).strip()
    ]
    node_map_allowed = [
        str(source_id).strip().upper()
        for source_id in state.get("node_evidence_map", {}).get(node_id, [])
        if str(source_id).strip()
    ]
    if ledger_allowed:
        return unique_preserve_order(ledger_allowed)
    return unique_preserve_order(contract_allowed + node_map_allowed)


def _previous_written_sections_context(state: "ReportState", current_node_id: str) -> str:
    drafts = state.get("draft_sections", {}) or {}
    sections: list[str] = []
    for node in state.get("outline_nodes", []) or []:
        node_id = str(node.get("node_id", "")).strip()
        if not node_id:
            continue
        if node_id == current_node_id:
            break
        draft = str(drafts.get(node_id, "")).strip()
        if not draft:
            continue
        title = str(node.get("title", "")).strip() or node_id
        sections.append(f"[{node_id}] {title}\n{draft}")
    return "\n\n".join(sections) or "- none"


def _ablation_no_prepost_enabled(state: "ReportState") -> bool:
    return bool(state.get("ablation_no_prepost", False))


def _writer_system_prompt(*, language: str, ablation_no_prepost: bool) -> str:
    prompt = load_prompt("writer.txt", language=language)
    if not ablation_no_prepost:
        return prompt

    if language == "en":
        prompt = prompt.replace(
            "Turn the section goal, Section Brief, and Evidence authorized by the current evidence_scope into formal English research-report prose.",
            "Turn the section goal, Planner-defined section constraints, and Evidence authorized by the current evidence_scope into formal English research-report prose.",
        )
        prompt = prompt.replace(
            "The current Section Brief and Evidence determine only what this section can safely say.",
            "The current Planner-defined section constraints and Evidence determine only what this section can safely say.",
        )
        prompt = prompt.replace(
            "- Do not mention this node, authorized evidence, prewrite checks, postwrite checks, or the user’s question as internal workflow concepts.\n",
            "",
        )
        prompt = prompt.replace(
            "- All substantive points in the Section Brief are covered.\n",
            "",
        )
        forbidden = ("section brief", "prewrite", "postwrite")
    else:
        prompt = prompt.replace(
            "请把章节目标、章节简报和当前 evidence_scope 允许使用的证据写成正式中文研究报告正文。",
            "请把章节目标、Planner 明确给出的章节约束和当前 evidence_scope 允许使用的证据写成正式中文研究报告正文。",
        )
        prompt = prompt.replace(
            "当前章节简报和当前证据只决定本节能安全写到什么程度。",
            "Planner 明确给出的当前章节约束和当前证据只决定本节能安全写到什么程度。",
        )
        prompt = prompt.replace(
            "- 不得写入本节点、允许证据、写前检查、写后检查、用户询问等内部流程语言。\n",
            "",
        )
        prompt = prompt.replace(
            "- 章节简报中的实质要点已覆盖。\n",
            "",
        )
        forbidden = ("章节简报", "写前检查", "写后检查")

    lowered = prompt.lower()
    leaked = [term for term in forbidden if term.lower() in lowered]
    if leaked:
        raise ValueError(
            "Ablation Writer prompt still contains prewrite/postwrite-only wording: "
            + ", ".join(leaked)
        )
    return prompt


def _format_constraint_lines(values: object, *, empty_label: str = "- none") -> str:
    items = [str(item).strip() for item in (values or []) if str(item).strip()]
    return "\n".join(f"- {item}" for item in items) or empty_label


def run_writer(state: "ReportState", runtime: "GraphRuntime") -> dict:
    started_at = datetime.now(timezone.utc)
    language = state_output_language(state)
    ablation_no_prepost = _ablation_no_prepost_enabled(state)
    system_prompt = _writer_system_prompt(
        language=language,
        ablation_no_prepost=ablation_no_prepost,
    )
    registry = EvidenceRegistry(state["evidence_registry"])
    citation_manager = runtime.tool_registry.get("citation_manager")
    current_node = _get_current_node(state)
    node_id = current_node["node_id"]
    _verbose_print(runtime, f"[START] writer node={node_id}")
    section_contract = state["section_contracts"].get(
        node_id,
        {
            "node_id": node_id,
            "section_title": current_node["title"],
            "section_goal": current_node["goal"],
            "evidence_scope": _sanitize_evidence_scope(current_node.get("evidence_scope")),
            "must_answer_questions": current_node.get("open_questions", []),
            "allowed_evidence_ids": [],
            "selected_evidence_ids": [],
            "last_written_selected_evidence_ids": [],
            "targeted_rewrite_required": False,
            "section_brief": "",
            "retrieval_brief": "",
            "evidence_limited": False,
            "missing_inline_citations": False,
            "critical_quality_issues": [],
            "postwrite_verdict": "pending",
            "postwrite_note": "",
            "postwrite_failure_type": "none",
            "recovery_action": "none",
            "global_scope_update": "",
            "global_scope_update_applied": False,
        },
    )
    section_title = section_contract["section_title"]
    section_goal = section_contract["section_goal"]
    section_brief = str(section_contract.get("section_brief", "")).strip()
    evidence_limited = bool(section_contract.get("evidence_limited", False))
    evidence_scope = _sanitize_evidence_scope(section_contract.get("evidence_scope") or current_node.get("evidence_scope"))
    contract_write_ready = (
        bool(section_contract.get("prewrite_completed", False))
        and bool(section_contract.get("prewrite_ready_to_write", False))
        and not bool(section_contract.get("prewrite_needs_baseline_retrieval", False))
        and bool(section_brief)
    )
    if ablation_no_prepost:
        if state["node_status"].get(node_id) != "write_ready":
            raise ValueError(
                f"ablation writer expected node '{node_id}' to be explicitly marked write_ready."
            )
    else:
        if state["node_status"].get(node_id) != "write_ready" and not contract_write_ready:
            raise ValueError(f"writer expected node '{node_id}' to have a write-ready prewrite contract.")
        if not section_brief:
            raise ValueError(f"writer requires a prewrite section brief for node '{node_id}' before drafting.")
    allowed_evidence_ids = _resolve_allowed_evidence_ids(state, node_id, section_contract)
    if not allowed_evidence_ids and not evidence_limited and not ablation_no_prepost:
        raise ValueError(f"writer requires legal evidence ids for node '{node_id}' before drafting.")
    # Scope defines the complete Writer permission window. Local nodes stay on their
    # node binding; global nodes may access the whole current Evidence Registry.
    # Prewrite Analyst checks sufficiency but does not narrow this set.
    selected_evidence_ids = list(allowed_evidence_ids)
    if not selected_evidence_ids and not evidence_limited and not ablation_no_prepost:
        raise ValueError(
            f"writer requires legal evidence ids for node '{node_id}' before drafting."
        )
    evidence_cards = registry.to_cards(selected_evidence_ids) if selected_evidence_ids else []
    drafts = dict(state["draft_sections"])
    node_status = dict(state["node_status"])
    status = "ok"
    rewrite_count = int(state.get("node_rewrite_counts", {}).get(node_id, 0))
    previous_draft = str(state["draft_sections"].get(node_id, "")).strip()
    targeted_rewrite_required = bool(section_contract.get("targeted_rewrite_required", False))
    rewrite_mode = bool(previous_draft and (rewrite_count > 0 or targeted_rewrite_required))
    if ablation_no_prepost:
        rewrite_mode = False
        previous_draft = ""
        targeted_rewrite_required = False
    # Writer receives the complete legal evidence window. For local nodes this is the
    # node binding. For global nodes it is a legal global pool, not a requirement to
    # cite or restate every card.
    relevant_cards = evidence_cards
    review_note = state["node_review_notes"].get(node_id, "").strip()
    postwrite_note = str(section_contract.get("postwrite_note", "")).strip()
    if ablation_no_prepost:
        review_note = ""
        postwrite_note = ""
    previous_sections_text = _previous_written_sections_context(state, node_id)
    question_lines = "\n".join(f"- {question}" for question in section_contract.get("must_answer_questions", [])) or "- none"
    dependency_lines = _format_constraint_lines(section_contract.get("dependencies", []))
    boundary_lines = _format_constraint_lines(section_contract.get("boundary_notes", []))
    out_of_scope_lines = _format_constraint_lines(section_contract.get("out_of_scope", []))
    anti_overlap_lines = _format_constraint_lines(section_contract.get("anti_overlap", []))
    current_outline_text = (
        str(state.get("research_plan", ""))
        .split("## Dynamic Outline Status", 1)[0]
        .strip()
    )
    if language == "en":
        prompt_parts = [
            f"Writing mode: {'rewrite' if rewrite_mode else ('evidence_limited' if evidence_limited else 'initial')}",
            f"Original user query (defines the global scope of the full report):\n{state['user_query']}",
            f"Normalized user query:\n{state['normalized_query']}",
            f"Current complete outline (for understanding this node's role in the full report; write only this node and do not expand other nodes):\n{current_outline_text or '- none'}",
            f"Current node id: {node_id}",
            f"Section title: {section_title}",
            f"Section goal: {section_goal}",
            "Output constraint: write only the section body in formal English. Do not add a Markdown heading. Citation markers must strictly use [S1] or [S1,S2]; do not put words such as reference/ref inside brackets.",
            "",
            *([] if ablation_no_prepost else [f"Section Brief:\n{section_brief}", "", f"Writing note:\n{review_note or '- none'}", ""]),
            *([
                f"Planner-defined dependencies:\n{dependency_lines}", "",
                f"Planner-defined boundary notes:\n{boundary_lines}", "",
                f"Planner-defined out-of-scope items:\n{out_of_scope_lines}", "",
                f"Planner-defined anti-overlap constraints:\n{anti_overlap_lines}", "",
            ] if ablation_no_prepost else []),
            f"Evidence-limited mode: {'yes' if evidence_limited else 'no'}",
            f"Evidence Scope: {evidence_scope}",
            f"Currently authorized evidence ids: {', '.join(selected_evidence_ids) or 'none'}", "",
            f"Must-answer questions:\n{question_lines}", "",
            "Prose boundary: do not expose internal mechanisms such as Agent/node/Evidence Registry/Evidence Card/Evidence ID/binding scope/Retriever/current retrieval/search or retrieval budget/system state. Do not use internal audit phrasing such as 'current Evidence is insufficient,' 'the current evidence registry has none,' 'this node has no evidence,' 'the Retriever found nothing,' 'according to Sxx evidence cards,' or 'as stated in the original text.'",
            "Normal research limitations are allowed: objectively state that public disclosures do not provide a comparable continuous five-year series, some years are undisclosed, fiscal years or statistical definitions differ so a unified CAGR is not calculated, a continuous series cannot be confirmed from public disclosures as of the research cutoff, currently verifiable public material supports only partial-year comparisons, or indicators under different regulatory regimes cannot be ranked directly by value. These describe data availability and comparability, not internal process leakage.",
            "Do not upgrade 'the current system did not obtain material' into strong nonexistence claims such as 'the company has never disclosed it,' 'the data does not exist anywhere in the world,' or 'no institution has ever published it' unless authorized evidence directly supports that claim. Prefer restrained language scoped to verifiable public disclosures as of the research cutoff.", "",
            (
                "Global-scope rule: the current Evidence Registry is the legal global source pool for this node, but you need not cite every item and must not mechanically repeat earlier prose to increase Evidence utilization. Select only Evidence directly relevant to the current synthesis, ranking, conclusion, or recommendation, and connect naturally to earlier sections."
                if evidence_scope == "global"
                else "Local-scope rule: preserve the node's existing strict Evidence boundary and make full use of bound Evidence directly relevant to its must-answer questions."
            ),
            "Previously generated report prose (for continuity, avoiding repetition, synthesis, and conclusions; a local node may not expand its authorized evidence ids from this text; a global node may selectively reuse it within its legal global pool):",
            previous_sections_text, "", f"Relevant evidence cards:\n{format_evidence_cards(relevant_cards)}",
        ]
    else:
        prompt_parts = [
        f"写作模式：{'rewrite' if rewrite_mode else ('evidence_limited' if evidence_limited else 'initial')}",
        f"原始用户问题（决定整篇报告全局范围）：\n{state['user_query']}",
        f"规范化用户问题：\n{state['normalized_query']}",
        f"当前完整大纲（用于理解当前节点在整篇报告中的职责；本次只写当前节点，不替其他节点展开）：\n{current_outline_text or '- none'}",
        f"当前节点 id：{node_id}",
        f"章节标题：{section_title}",
        f"章节目标：{section_goal}",
        "输出约束：只写中文正文，不要添加 Markdown 标题；引用标记必须严格使用 [S1] 或 [S1,S2] 形式，方括号内不要出现 reference/ref/参考 等词。",
        "",
        *([] if ablation_no_prepost else [f"章节简报：\n{section_brief}", "", f"写作说明：\n{review_note or '- none'}", ""]),
        *([
            f"Planner 明确的依赖关系：\n{dependency_lines}", "",
            f"Planner 明确的边界说明：\n{boundary_lines}", "",
            f"Planner 明确的本节排除项：\n{out_of_scope_lines}", "",
            f"Planner 明确的防重复约束：\n{anti_overlap_lines}", "",
        ] if ablation_no_prepost else []),
        f"证据不足模式：{'yes' if evidence_limited else 'no'}",
        f"Evidence Scope：{evidence_scope}",
        f"当前合法 evidence ids：{', '.join(selected_evidence_ids) or 'none'}",
        "",
        f"必须回答的问题：\n{question_lines}",
        "",
        "正文表达边界：不得向读者暴露 Agent/node/Evidence Registry/Evidence Card/Evidence ID/绑定范围/Retriever/本次检索/搜索或检索预算/系统状态等内部机制。不要写‘当前 Evidence 不足’‘当前证据库没有’‘本节点没有证据’‘Retriever 没搜到’‘根据 Sxx 证据卡’‘原文如此’等内部审计式表述。",
        "正常研究限制是允许的：可以客观说明公开披露未提供连续五年的可比序列、部分年份未披露、财年或统计口径不同而不计算统一 CAGR、截至资料截点尚无法从公开披露确认连续序列、当前可核实公开资料只支持部分年份比较、不同监管指标不可直接按数值排序等。这样的表述描述数据可得性和可比性，不属于内部过程泄露。",
        "但不能把‘当前系统没有获得资料’升级成‘该公司从未披露’‘世界范围不存在该数据’‘没有任何机构发布过’等强不存在结论，除非合法证据能够直接支持。优先使用截至资料截点、当前可核实公开披露范围内的克制表述。",
        "",
        (
            "global scope 使用规则：当前 Evidence Registry 是本节点合法可用的全局资料池，但不要求逐条引用，也不得为了提高 Evidence utilization 机械重复前文。只选择与当前综合判断、排序、结论或推荐直接相关的 Evidence，自然承接前序章节。"
            if evidence_scope == "global"
            else "local scope 使用规则：保持当前节点既有严格 Evidence 边界，并充分利用与本节点必须回答问题直接相关的绑定 Evidence。"
        ),
        "此前已经生成的报告正文（用于承接前文、避免重复、完成综合分析和总结；local 节点不得据此扩大合法 evidence ids；global 节点可依据其全局合法资料池选择性复用）：",
        previous_sections_text,
        "",
        f"相关证据卡片：\n{format_evidence_cards(relevant_cards)}",
    ]
    if evidence_limited:
        prompt_parts.extend(
            ([
                "", "Evidence-limited writing requirements:",
                "- Preserve this section's logical function, but write it as formal English review prose.",
                "- Do not invent data or source conclusions; cite only authorized evidence ids.",
                "- If the section draws a conclusion from evidence cards, retain the corresponding citation in the prose.",
                "- Omit or compress unsupported non-core details. If an explicit user requirement encounters public-information limits, describe only the public research scope, comparable definitions, or disclosure boundaries in natural language about the subject.",
                "- Do not use internal audit language about Agent, this node, Evidence Registry/Evidence Card, binding scope, Retriever, current retrieval, search budget, or numbered evidence. Formal research language may describe public disclosure scope, comparable definitions, missing years, or the research cutoff.",
            ] if language == "en" else
            [
                "",
                "证据不足模式写作要求：",
                "- 保留本小节的逻辑功能，但必须写成正式中文综述正文。",
                "- 不编造数据或来源结论；只能引用允许使用的 evidence ids。",
                "- 如果本节依据证据卡片形成判断，正文必须保留对应引用。",
                "- 若非核心细节缺少可靠支持，优先省略或缩写；若用户核心要求存在公开资料局限，只用面向研究对象的自然表述说明公开研究范围、可比口径或资料披露边界。",
                "- 不要写 Agent、本节点、Evidence Registry/Evidence Card、绑定范围、Retriever、本次检索、搜索预算、基于编号证据等内部审计式表达；可以用正式研究语言说明公开披露范围、可比口径、部分年份缺失或资料截点限制。",
            ])
        )
    if rewrite_mode:
        prompt_parts.extend(
            ([
                "", f"Rewrite count: {rewrite_count}",
                f"Evidence-refresh rewrite: {'yes' if targeted_rewrite_required else 'no'}",
                "Rewrite only the current node; do not draft other sections.",
                "Use the postwrite note to fix unsupported claims, missing evidence, and structural problems while remaining within the authorized evidence boundary.",
                "", f"Postwrite note to address:\n{postwrite_note or '- none'}", "", f"Previous draft for the current node:\n{previous_draft}",
            ] if language == "en" else
            [
                "",
                f"重写次数：{rewrite_count}",
                f"证据刷新重写：{'yes' if targeted_rewrite_required else 'no'}",
                "这只是在重写当前节点；不要起草其他章节。",
                "请依据 postwrite note 修复无证据支撑的断言、缺失证据和结构问题，同时保持在允许证据范围内。",
                "",
                f"需要处理的 postwrite note：\n{postwrite_note or '- none'}",
                "",
                f"当前节点上一版草稿：\n{previous_draft}",
            ])
        )
    user_prompt = "\n".join(prompt_parts) + "\n"
    raw_writer_usage = None
    try:
        section_body = runtime.llm_service.complete("writer", system_prompt, user_prompt)
        raw_writer_usage = getattr(runtime.llm_service, "last_call_usage", None)
    except Exception:
        if not runtime.config.offline_fallback:
            raise
        section_body = _fallback_section_body(
            section_title=section_title,
            section_goal=section_goal,
            relevant_cards=relevant_cards,
            section_brief=section_brief,
            review_note=review_note,
            language=language,
        )
        status = "fallback"

    cleaned = compact_markdown_body(_strip_source_footer_lines(_strip_raw_urls(section_body)))
    empty_model_output = False
    if not cleaned:
        empty_model_output = True
        cleaned = compact_markdown_body(
            _strip_raw_urls(
                _fallback_section_body(
                    section_title=section_title,
                    section_goal=section_goal,
                    relevant_cards=relevant_cards,
                    section_brief=section_brief,
                    review_note=review_note,
                    language=language,
                )
            )
        )
        if status == "ok":
            status = "fallback_empty_output"
    master_source_ids = set(state.get("evidence_master_ledger", {}).get("master_source_ids", [])) or {
        entry["source_id"] for entry in state["evidence_registry"]
    }
    malformed_citation_findings = citation_manager.find_malformed_citation_markers(cleaned)
    raw_cited_source_ids = citation_manager.extract_source_ids(cleaned)
    unknown_source_ids = [source_id for source_id in raw_cited_source_ids if source_id not in master_source_ids]
    unauthorized_source_ids = [source_id for source_id in raw_cited_source_ids if source_id not in selected_evidence_ids]
    cleaned = citation_manager.normalize_inline_citations(cleaned, set(selected_evidence_ids))
    used_source_ids = citation_manager.extract_source_ids(cleaned)
    missing_inline_citations = bool(selected_evidence_ids) and not used_source_ids
    drafts[node_id] = cleaned
    node_status[node_id] = "drafted"
    node_evidence_map = {
        existing_node_id: unique_preserve_order(list(source_ids))
        for existing_node_id, source_ids in state.get("node_evidence_map", {}).items()
    }
    if allowed_evidence_ids and evidence_scope == "local":
        node_evidence_map[node_id] = unique_preserve_order(
            list(node_evidence_map.get(node_id, [])) + list(allowed_evidence_ids)
        )
    section_contracts = {
        existing_node_id: dict(contract)
        for existing_node_id, contract in state["section_contracts"].items()
    }
    updated_contract = dict(section_contract)
    updated_contract["postwrite_verdict"] = "pending"
    updated_contract["postwrite_note"] = ""
    updated_contract["postwrite_failure_type"] = "none"
    updated_contract["recovery_action"] = "none"
    updated_contract["evidence_limited"] = evidence_limited
    updated_contract["allowed_evidence_ids"] = list(allowed_evidence_ids)
    updated_contract["selected_evidence_ids"] = list(selected_evidence_ids)
    updated_contract["last_written_selected_evidence_ids"] = list(selected_evidence_ids)
    updated_contract["targeted_rewrite_required"] = False
    updated_contract["missing_inline_citations"] = missing_inline_citations
    updated_contract["critical_quality_issues"] = []
    section_contracts[node_id] = updated_contract

    node_used_evidence_ids = {
        existing_node_id: unique_preserve_order(list(source_ids))
        for existing_node_id, source_ids in state.get("node_used_evidence_ids", {}).items()
    }
    node_used_evidence_ids[node_id] = used_source_ids
    global_used_source_ids = unique_preserve_order(
        list(state.get("global_used_source_ids", [])) + used_source_ids
    )
    node_citation_trace = {
        existing_node_id: unique_preserve_order(list(source_ids))
        for existing_node_id, source_ids in state.get("node_citation_trace", {}).items()
    }
    node_citation_trace[node_id] = raw_cited_source_ids

    evidence_master_ledger = dict(state.get("evidence_master_ledger", {}))
    ledger_allowed = {
        existing_node_id: list(source_ids)
        for existing_node_id, source_ids in (evidence_master_ledger.get("node_allowed_evidence_ids") or {}).items()
    }
    ledger_allowed[node_id] = list(allowed_evidence_ids)
    ledger_used = {
        existing_node_id: unique_preserve_order(list(source_ids))
        for existing_node_id, source_ids in (evidence_master_ledger.get("node_used_evidence_ids") or {}).items()
    }
    ledger_used[node_id] = used_source_ids
    ledger_trace = {
        existing_node_id: unique_preserve_order(list(source_ids))
        for existing_node_id, source_ids in (evidence_master_ledger.get("node_citation_trace") or {}).items()
    }
    ledger_trace[node_id] = raw_cited_source_ids
    ledger_global_used = unique_preserve_order(
        list(evidence_master_ledger.get("global_used_source_ids", [])) + used_source_ids
    )
    evidence_master_ledger["node_allowed_evidence_ids"] = ledger_allowed
    evidence_master_ledger["node_used_evidence_ids"] = ledger_used
    evidence_master_ledger["node_citation_trace"] = ledger_trace
    evidence_master_ledger["global_used_source_ids"] = ledger_global_used

    citation_validation_errors = unique_preserve_order(list(state.get("citation_validation_errors", [])))
    for source_id in unknown_source_ids:
        citation_validation_errors.append(
            f"writer[{node_id}] unknown source citation removed: {source_id}"
        )
    for source_id in unauthorized_source_ids:
        citation_validation_errors.append(
            f"writer[{node_id}] unauthorized source citation removed: {source_id}"
        )
    for finding in malformed_citation_findings:
        citation_validation_errors.append(
            f"writer[{node_id}] malformed citation marker: {finding}"
        )
    citation_validation_errors = unique_preserve_order(citation_validation_errors)
    writer_settings = runtime.config.resolve_role("writer")
    writer_mode = "rewrite" if rewrite_mode else ("evidence_limited" if evidence_limited else "initial")
    writer_token_usage_by_node = append_writer_usage_record(
        state.get("writer_token_usage_by_node", {}),
        node_id=node_id,
        mode=writer_mode,
        rewrite_count=rewrite_count,
        status=status,
        raw_usage=raw_writer_usage,
        provider=writer_settings.provider,
        configured_model=writer_settings.model,
        draft_character_count=len(cleaned),
    )
    run_logs = state["run_logs"] + [
        build_node_log(
            node_name="writer",
            started_at=started_at,
            input_summary=(
                f"{node_id} | {section_title} | "
                f"{len(relevant_cards)} evidence card(s)"
            ),
            output_summary=f"drafted {node_id}",
            status=status,
            extra={
                "node_id": node_id,
                "brief": "not_used_ablation" if ablation_no_prepost else "present",
                "ablation_no_prepost": "true" if ablation_no_prepost else "false",
                "mode": writer_mode,
                "rewrite_attempt": str(rewrite_count) if rewrite_mode else "0",
                "postwrite_note": "present" if rewrite_mode and postwrite_note else "none",
                "missing_inline_citations": "true" if missing_inline_citations else "false",
                "previous_draft": "present" if rewrite_mode and previous_draft else "none",
                "evidence_limited": "yes" if evidence_limited else "no",
                "evidence_scope": evidence_scope,
                "selected_sources": str(len(selected_evidence_ids)),
                "allowed_sources": str(len(allowed_evidence_ids)),
                "used_sources": str(len(used_source_ids)),
                "removed_unknown_citations": str(len(unknown_source_ids)),
                "removed_unauthorized_citations": str(len(unauthorized_source_ids)),
                "empty_model_output": "yes" if empty_model_output else "no",
            },
        )
    ]
    _verbose_print(runtime, f"[END] writer node={node_id}")
    updates = {
        "draft_sections": drafts,
        "node_status": node_status,
        "section_contracts": section_contracts,
        "node_evidence_map": node_evidence_map,
        "node_used_evidence_ids": node_used_evidence_ids,
        "global_used_source_ids": global_used_source_ids,
        "node_citation_trace": node_citation_trace,
        "citation_validation_errors": citation_validation_errors,
        "evidence_master_ledger": evidence_master_ledger,
        "writer_token_usage_by_node": writer_token_usage_by_node,
        "run_logs": run_logs,
    }
    persist_incremental_state(runtime.run_dir, {**state, **updates}, node_id=node_id)
    return updates
