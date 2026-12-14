from __future__ import annotations

import re
from typing import Any, Iterable


CITATION_PATTERN = re.compile(r"\[\s*(S\d+(?:\s*,\s*S\d+)*)\s*\]")
NUMBERED_CITATION_PATTERN = re.compile(r"^\[\s*\d+(?:\s*,\s*\d+)*\s*\]$")
SOURCE_RANGE_PATTERN = re.compile(r"\[\s*(S\d+)\s*[-\u2013\u2014]\s*(S\d+)\s*\]")
BARE_SOURCE_PATTERN = re.compile(r"(?<![A-Za-z0-9\[,])(S\d+)(?![A-Za-z0-9\]])")
BRACKETED_MARKER_PATTERN = re.compile(r"\[[^\n]{0,160}?\]")
REFERENCE_WRAPPER_PATTERN = re.compile(r"\[\s*(?:\u53c2\u8003|ref(?:erence)?s?|citation)s?[^\n]{0,160}?\]", re.IGNORECASE)
NESTED_BRACKET_PATTERN = re.compile(r"\[[^\n\]]*\[[^\n]{0,160}?\]")
REFERENCE_BARE_SOURCE_PATTERN = re.compile(r"(?:\u53c2\u8003|ref(?:erence)?s?|citation)s?\s*S\d+", re.IGNORECASE)
SOURCE_OR_NUMBER_TOKEN_PATTERN = re.compile(r"S\d+|\d+")


class CitationManager:
    @staticmethod
    def _unique_source_ids(source_ids: Iterable[str]) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for source_id in source_ids:
            normalized = str(source_id).strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            ordered.append(normalized)
        return ordered

    @staticmethod
    def _expand_source_ranges(markdown: str) -> str:
        def replacer(match: re.Match[str]) -> str:
            start_num = int(match.group(1)[1:])
            end_num = int(match.group(2)[1:])
            if start_num > end_num or end_num - start_num > 50:
                return match.group(0)
            return "[" + ",".join(f"S{number}" for number in range(start_num, end_num + 1)) + "]"

        return SOURCE_RANGE_PATTERN.sub(replacer, markdown)

    def extract_source_ids(self, markdown: str) -> list[str]:
        markdown = self._expand_source_ranges(markdown)
        ordered: list[str] = []
        for match in CITATION_PATTERN.finditer(markdown):
            for source_id in [item.strip() for item in match.group(1).split(",")]:
                if source_id and source_id not in ordered:
                    ordered.append(source_id)
        for match in BARE_SOURCE_PATTERN.finditer(markdown):
            source_id = match.group(1).strip()
            if source_id and source_id not in ordered:
                ordered.append(source_id)
        return ordered

    def normalize_inline_citations(self, markdown: str, valid_source_ids: Iterable[str]) -> str:
        markdown = self._expand_source_ranges(markdown)
        valid = set(valid_source_ids)

        def replacer(match: re.Match[str]) -> str:
            source_ids = []
            for source_id in [item.strip() for item in match.group(1).split(",")]:
                if source_id in valid and source_id not in source_ids:
                    source_ids.append(source_id)
            if not source_ids:
                return ""
            ordered = sorted(source_ids, key=lambda item: int(item[1:]))
            return f"[{','.join(ordered)}]"

        normalized = CITATION_PATTERN.sub(replacer, markdown)

        def bare_replacer(match: re.Match[str]) -> str:
            source_id = match.group(1).strip()
            return f"[{source_id}]" if source_id in valid else ""

        normalized = BARE_SOURCE_PATTERN.sub(bare_replacer, normalized)
        normalized = re.sub(r"[ \t]{2,}", " ", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    def build_source_number_map(self, source_ids: Iterable[str]) -> dict[str, int]:
        ordered_ids = self._unique_source_ids(source_ids)
        return {source_id: index for index, source_id in enumerate(ordered_ids, start=1)}

    def normalize_numbered_citations(self, markdown: str, source_number_map: dict[str, int]) -> str:
        markdown = self._expand_source_ranges(markdown)

        def replacer(match: re.Match[str]) -> str:
            numbers: list[int] = []
            for source_id in [item.strip() for item in match.group(1).split(",")]:
                if source_id in source_number_map:
                    number = source_number_map[source_id]
                    if number not in numbers:
                        numbers.append(number)
            if not numbers:
                return ""
            ordered_numbers = sorted(numbers)
            return f"[{','.join(str(number) for number in ordered_numbers)}]"

        normalized = CITATION_PATTERN.sub(replacer, markdown)

        def bare_replacer(match: re.Match[str]) -> str:
            source_id = match.group(1).strip()
            number = source_number_map.get(source_id)
            return f"[{number}]" if number else ""

        normalized = BARE_SOURCE_PATTERN.sub(bare_replacer, normalized)
        normalized = re.sub(r"[ \t]{2,}", " ", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    def find_malformed_citation_markers(self, markdown: str, *, final: bool = False) -> list[str]:
        findings: list[str] = []
        seen_markers: set[str] = set()
        text = str(markdown or "")
        valid_pattern = NUMBERED_CITATION_PATTERN if final else CITATION_PATTERN

        def add(marker: str, reason: str) -> None:
            cleaned = re.sub(r"\s+", " ", str(marker or "")).strip()
            if not cleaned or cleaned in seen_markers:
                return
            seen_markers.add(cleaned)
            findings.append(f"{reason}: {cleaned[:120]}")

        for match in REFERENCE_WRAPPER_PATTERN.finditer(text):
            marker = match.group(0)
            if SOURCE_OR_NUMBER_TOKEN_PATTERN.search(marker):
                add(marker, "malformed citation marker uses reference prose inside brackets")

        for match in NESTED_BRACKET_PATTERN.finditer(text):
            marker = match.group(0)
            if SOURCE_OR_NUMBER_TOKEN_PATTERN.search(marker):
                add(marker, "malformed citation marker contains nested brackets")

        for match in BRACKETED_MARKER_PATTERN.finditer(text):
            marker = match.group(0)
            if valid_pattern.fullmatch(marker):
                continue
            has_source_id = bool(re.search(r"S\d+", marker))
            has_reference_cue = bool(re.search(r"\u53c2\u8003|ref(?:erence)?s?|citation", marker, flags=re.IGNORECASE))
            has_nested_bracket = "[" in marker[1:]
            if has_source_id or has_reference_cue or has_nested_bracket:
                add(marker, "malformed citation marker does not match the required bracket format")

        for match in REFERENCE_BARE_SOURCE_PATTERN.finditer(text):
            add(match.group(0), "malformed citation marker uses reference prose before a source id")

        if final:
            for match in re.finditer(r"S\d+(?=\])", text):
                add(match.group(0), "final report still contains an internal source id")

        return list(dict.fromkeys(findings))

    def validate_numbering_map(self, source_number_map: dict[str, int]) -> list[str]:
        errors: list[str] = []
        if not source_number_map:
            return errors
        number_to_source: dict[int, str] = {}
        for source_id, number in source_number_map.items():
            if number <= 0:
                errors.append(f"Invalid citation number '{number}' for source '{source_id}'.")
                continue
            if number in number_to_source and number_to_source[number] != source_id:
                errors.append(
                    f"Duplicate citation number '{number}' mapped to both '{number_to_source[number]}' and '{source_id}'."
                )
                continue
            number_to_source[number] = source_id
        return errors

    def unknown_source_ids(self, markdown: str, registry_entries: list[dict[str, Any]]) -> list[str]:
        known = {entry["source_id"] for entry in registry_entries}
        return [source_id for source_id in self.extract_source_ids(markdown) if source_id not in known]

    @staticmethod
    def _clean_reference_text(value: Any) -> str:
        cleaned = re.sub(r"\s+", " ", str(value or "").replace("\u00a0", " ")).strip()
        return cleaned.strip(" .")

    @staticmethod
    def _publication_year(raw_date: Any) -> str:
        match = re.search(r"(?:19|20)\d{2}", str(raw_date or ""))
        return match.group(0) if match else ""

    @classmethod
    def _format_authors(cls, raw_authors: Any) -> str:
        authors: list[str] = []
        if isinstance(raw_authors, str):
            authors = [item.strip() for item in re.split(r";|\band\b", raw_authors) if item.strip()]
        elif isinstance(raw_authors, list):
            for item in raw_authors:
                if isinstance(item, str):
                    name = item.strip()
                elif isinstance(item, dict):
                    name_parts = [
                        str(item.get(key, "")).strip()
                        for key in ("last_name", "fore_name", "initials", "collective_name", "name")
                        if str(item.get(key, "")).strip()
                    ]
                    name = " ".join(name_parts[:2]).strip()
                else:
                    name = ""
                if name:
                    authors.append(cls._clean_reference_text(name))
        authors = [author for author in authors if author]
        if not authors:
            return ""
        if len(authors) > 3:
            return ", ".join(authors[:3]) + ", et al"
        return ", ".join(authors)

    @staticmethod
    def _source_marker(source_type: str, journal: str) -> str:
        normalized = str(source_type or "").strip().lower()
        if journal or normalized in {"paper", "article", "journal"}:
            return "J"
        if normalized in {"book", "monograph"}:
            return "M"
        return "EB/OL"

    @classmethod
    def _format_gbt_reference(cls, entry: dict[str, Any], reference_label: str) -> str:
        metadata = dict(entry.get("raw_metadata", {}) or {})
        title = cls._clean_reference_text(metadata.get("title") or entry.get("title") or "Untitled")
        title = re.sub(r"\.{2,}$", ".", title).strip(" .")
        authors = cls._format_authors(metadata.get("authors") or metadata.get("author") or entry.get("authors"))
        journal = cls._clean_reference_text(metadata.get("journal") or entry.get("journal"))
        year = cls._publication_year(metadata.get("pub_date") or metadata.get("year") or entry.get("access_time"))
        volume = cls._clean_reference_text(metadata.get("volume") or entry.get("volume"))
        issue = cls._clean_reference_text(metadata.get("issue") or entry.get("issue"))
        pages = cls._clean_reference_text(metadata.get("pages") or metadata.get("pagination") or entry.get("pages"))
        doi = cls._clean_reference_text(metadata.get("doi") or entry.get("doi"))
        pmid = cls._clean_reference_text(metadata.get("pmid") or entry.get("pmid"))
        url = cls._clean_reference_text(entry.get("url"))
        marker = cls._source_marker(str(entry.get("source_type", "")), journal)

        prefix = f"[{reference_label}] "
        author_part = f"{authors}. " if authors else ""
        parts = [f"{prefix}{author_part}{title}[{marker}]."]
        publication = ""
        if journal:
            publication = journal
            if year:
                publication += f", {year}"
            if volume:
                publication += f", {volume}"
                if issue:
                    publication += f"({issue})"
            elif issue:
                publication += f", ({issue})"
            if pages:
                publication += f": {pages}"
            publication += "."
        elif year:
            publication = f"{year}."
        if publication:
            parts.append(publication)
        identifiers: list[str] = []
        if doi:
            identifiers.append(f"DOI: {doi}.")
        if pmid:
            identifiers.append(f"PMID: {pmid}.")
        if url:
            identifiers.append(f"URL: {url}.")
        parts.extend(identifiers)
        return " ".join(part for part in parts if part).strip()

    def build_references(
        self,
        registry_entries: list[dict[str, Any]],
        used_source_ids: list[str] | None = None,
        language: str = "zh",
    ) -> str:
        used = set(used_source_ids or [])
        lines = ["## References" if language == "en" else "## \u53c2\u8003\u6587\u732e", ""]
        for entry in registry_entries:
            if used and entry["source_id"] not in used:
                continue
            lines.append(self._format_gbt_reference(entry, str(entry["source_id"])))
        if len(lines) == 2:
            lines.append("No cited references." if language == "en" else "\u6682\u65e0\u5df2\u5f15\u7528\u6587\u732e\u3002")
        return "\n".join(lines)

    def build_numbered_references(
        self,
        registry_entries: list[dict[str, Any]],
        source_number_map: dict[str, int],
        used_source_ids: list[str] | None = None,
        language: str = "zh",
    ) -> str:
        registry_by_source = {entry["source_id"]: entry for entry in registry_entries}
        ordered_source_ids = self._unique_source_ids(used_source_ids or source_number_map.keys())
        lines = ["## References" if language == "en" else "## \u53c2\u8003\u6587\u732e", ""]
        for source_id in ordered_source_ids:
            if source_id not in source_number_map:
                continue
            entry = registry_by_source.get(source_id)
            if not entry:
                continue
            reference_number = source_number_map[source_id]
            lines.append(self._format_gbt_reference(entry, str(reference_number)))
        if len(lines) == 2:
            lines.append("No cited references." if language == "en" else "\u6682\u65e0\u5df2\u5f15\u7528\u6587\u732e\u3002")
        return "\n".join(lines)
