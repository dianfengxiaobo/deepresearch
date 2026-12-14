from __future__ import annotations

from typing import Any, Callable


def format_outline_query_history(
    state: dict[str, Any],
    *,
    source_id_formatter: Callable[[str], str] | None = None,
    language: str = "zh",
) -> str:
    """Render executed outline-retrieval history for model context.

    This is intentionally a mechanical formatter only: it preserves the model-generated
    problem/query text and recorded retrieval outcomes without making semantic judgments.
    """
    records: list[dict[str, Any]] = []
    for diagnostic in state.get("retrieval_diagnostics", []) or []:
        if not isinstance(diagnostic, dict) or str(diagnostic.get("retrieval_mode", "")) != "outline_global":
            continue
        records.extend(item for item in diagnostic.get("query_history_records", []) or [] if isinstance(item, dict))
    if not records:
        return "- none"

    blocks: list[str] = []
    for record in records:
        evidence_items = [item for item in record.get("returned_evidence", []) or [] if isinstance(item, dict)]
        if evidence_items:
            result_lines: list[str] = []
            for item in evidence_items:
                source_id = str(item.get("source_id", ""))
                display_source_id = source_id_formatter(source_id) if source_id_formatter is not None else source_id
                separator = ": " if language == "en" else "："
                result_lines.append(f"  - {display_source_id}{separator}{item.get('summary', '')}")
            result_text = "\n".join(result_lines)
        else:
            result_text = "  - No new Evidence was admitted." if language == "en" else "  - 未产生新增证据。"
        target_ids = [str(item) for item in record.get("target_ids", []) or [] if str(item).strip()]
        if language == "en":
            blocks.append(
                f"Target sections:\n{', '.join(target_ids) or 'not recorded'}\n\n"
                f"Retrieval problem:\n{record.get('problem', '')}\n\n"
                f"Executed query:\n{record.get('query', '')}\n\n"
                f"Returned result:\n{result_text}"
            )
        else:
            blocks.append(
                f"目标章节：\n{', '.join(target_ids) or '未记录'}\n\n"
                f"检索问题：\n{record.get('problem', '')}\n\n"
                f"已执行查询：\n{record.get('query', '')}\n\n"
                f"返回结果：\n{result_text}"
            )
    return "\n\n".join(blocks)


def format_node_query_history(
    state: dict[str, Any],
    *,
    node_id: str,
    language: str = "zh",
) -> str:
    """Render complete executed retrieval history for one writing node.

    This remains a mechanical formatter: it only exposes the model-authored
    target_ids/problem/query together with the actually admitted new evidence
    already recorded by Retriever. It makes no semantic judgment or rewrite.
    """
    normalized_node_id = str(node_id).strip()
    if not normalized_node_id:
        return "- none"

    blocks: list[str] = []
    round_index = 0
    for diagnostic in state.get("retrieval_diagnostics", []) or []:
        if not isinstance(diagnostic, dict):
            continue
        retrieval_mode = str(diagnostic.get("retrieval_mode", "")).strip()
        if retrieval_mode == "outline_global":
            continue
        if str(diagnostic.get("node_id", "")).strip() != normalized_node_id:
            continue
        records = [
            item
            for item in diagnostic.get("query_history_records", []) or []
            if isinstance(item, dict)
        ]
        if not records:
            continue
        round_index += 1
        phase_label = (
            ("postwrite targeted retrieval" if retrieval_mode == "targeted" else "prewrite retrieval")
            if language == "en"
            else ("写后定向检索" if retrieval_mode == "targeted" else "写前检索")
        )
        query_blocks: list[str] = []
        for query_index, record in enumerate(records, start=1):
            evidence_items = [
                item
                for item in record.get("returned_evidence", []) or []
                if isinstance(item, dict)
            ]
            if evidence_items:
                result_lines = [
                    f"    - {str(item.get('source_id', '')).strip()}：{str(item.get('summary', '')).strip()}"
                    for item in evidence_items
                    if str(item.get("source_id", "")).strip()
                ]
                result_text = "\n".join(result_lines) or (
                    "    - No new Evidence was admitted." if language == "en" else "    - 未产生新增准入证据。"
                )
            else:
                result_text = "    - No new Evidence was admitted." if language == "en" else "    - 未产生新增准入证据。"
            target_ids = [
                str(item).strip()
                for item in record.get("target_ids", []) or []
                if str(item).strip()
            ]
            if language == "en":
                query_blocks.append(
                    f"  Query {query_index}\n"
                    f"  target_ids: {', '.join(target_ids) or 'not recorded'}\n"
                    f"  problem: {str(record.get('problem', '')).strip()}\n"
                    f"  query: {str(record.get('query', '')).strip()}\n"
                    f"  Newly admitted Evidence from this query:\n{result_text}"
                )
            else:
                query_blocks.append(
                    f"  查询 {query_index}\n"
                    f"  target_ids：{', '.join(target_ids) or '未记录'}\n"
                    f"  problem：{str(record.get('problem', '')).strip()}\n"
                    f"  query：{str(record.get('query', '')).strip()}\n"
                    f"  本查询实际新增准入证据：\n{result_text}"
                )
        round_label = f"Round {round_index} ({phase_label}):" if language == "en" else f"第 {round_index} 轮（{phase_label}）："
        blocks.append(round_label + "\n" + "\n".join(query_blocks))

    return "\n\n".join(blocks) or "- none"

