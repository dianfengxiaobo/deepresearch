from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from app.tools.base import BaseTool, ToolResult


class PubMedSearchTool(BaseTool):
    name = "pubmed_search"
    description = (
        "Biomedical and medical literature search on PubMed. Prefer for disease, drug, treatment, clinical "
        "questions, trials, reviews, and medical guidelines. Returns metadata and abstract-level evidence only, "
        "not PDF/full-text retrieval."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Biomedical query for PubMed.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of papers to return (1-5).",
                "default": 5,
                "minimum": 1,
                "maximum": 5,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    efetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        email: str | None = None,
        tool: str | None = None,
        timeout: int = 40,
        verbose_console: bool = False,
    ):
        self.api_key = api_key
        self.email = str(email or "").strip() or None
        self.tool = str(tool or "multi_agent_research").strip() or "multi_agent_research"
        self.timeout = timeout
        self.verbose_console = verbose_console

    def run(self, query: str, limit: int = 5) -> list[ToolResult]:
        normalized_query = " ".join(str(query).split())
        if not normalized_query:
            return []
        safe_limit = max(1, min(int(limit), 5))
        effective_query = normalized_query
        pmids: list[str] = []
        for candidate_query in self._query_variants(normalized_query):
            pmids = self._search_pmids(candidate_query, safe_limit)
            if pmids:
                effective_query = candidate_query
                break
        if not pmids:
            return []
        if self.verbose_console and effective_query != normalized_query:
            print(
                f'[PUBMED-RELAX] original_chars={len(normalized_query)} effective="{effective_query}"',
                flush=True,
            )

        metadata_by_pmid = self._fetch_pubmed_details(pmids)
        results: list[ToolResult] = []
        for rank, pmid in enumerate(pmids, start=1):
            metadata = metadata_by_pmid.get(pmid)
            if not metadata:
                continue
            title = metadata.get("title") or f"PubMed article {pmid}"
            abstract = metadata.get("abstract", "").strip()
            journal = metadata.get("journal", "").strip()
            pub_date = metadata.get("pub_date", "").strip()
            doi = metadata.get("doi", "").strip()
            snippet = abstract or self._fallback_snippet(journal=journal, pub_date=pub_date, query=normalized_query)
            results.append(
                ToolResult(
                    title=title,
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    source_type="paper",
                    snippet=snippet,
                    locator="Abstract" if abstract else None,
                    confidence=0.8 if abstract else 0.66,
                    raw_metadata={
                        "query": normalized_query,
                        "effective_query": effective_query,
                        "query_relaxed": effective_query != normalized_query,
                        "rank": rank,
                        "pmid": pmid,
                        "journal": journal,
                        "pub_date": pub_date,
                        "doi": doi,
                        "abstract": abstract,
                    },
                )
            )
        return results[:safe_limit]

    @staticmethod
    def _query_variants(query: str) -> list[str]:
        normalized = " ".join(str(query).split())
        if not normalized:
            return []
        variants = [normalized]
        if re.search(r"\[[^]]+\]|\b(?:AND|OR|NOT)\b", normalized, flags=re.IGNORECASE):
            return variants

        stopwords = {
            "a", "an", "and", "are", "as", "assess", "assessment", "at", "based", "by",
            "current", "evidence", "for", "from", "in", "into", "of", "on", "or", "published",
            "public", "recent", "research", "source", "sources", "study", "studies", "the", "through",
            "to", "using", "with",
        }
        raw_tokens = re.findall(r"[A-Za-z][A-Za-z0-9'-]*|(?:19|20)\d{2}", normalized)
        years = sorted({int(token) for token in raw_tokens if re.fullmatch(r"(?:19|20)\d{2}", token)})
        content_terms: list[str] = []
        seen_terms: set[str] = set()
        for token in raw_tokens:
            lowered = token.lower().strip("'-")
            if not lowered or lowered in stopwords or token.isdigit():
                continue
            if lowered in seen_terms:
                continue
            seen_terms.add(lowered)
            content_terms.append(token)

        if len(content_terms) <= 4:
            return variants
        date_filter = ""
        if years:
            start_year, end_year = min(years), max(years)
            date_filter = f' AND ("{start_year}"[Date - Publication] : "{end_year}"[Date - Publication])'
        for term_limit in (6, 4):
            compact = " ".join(content_terms[:term_limit]).strip()
            if not compact:
                continue
            candidate = f"{compact}{date_filter}"
            if candidate not in variants:
                variants.append(candidate)
        return variants


    def _search_pmids(self, query: str, limit: int) -> list[str]:
        params = self._base_params()
        params.update(
            {
                "db": "pubmed",
                "term": query,
                "retmode": "json",
                "retmax": str(limit),
            }
        )
        request_url = f"{self.esearch_url}?{urlencode(params)}"
        request = Request(request_url, headers={"Accept": "application/json"}, method="GET")
        payload = json.loads(self._read_with_retry(request, operation="esearch").decode("utf-8"))

        idlist = payload.get("esearchresult", {}).get("idlist", [])
        return [str(pmid).strip() for pmid in idlist if str(pmid).strip()]

    def _fetch_pubmed_details(self, pmids: list[str]) -> dict[str, dict[str, str]]:
        params = self._base_params()
        params.update(
            {
                "db": "pubmed",
                "id": ",".join(pmids),
                "retmode": "xml",
            }
        )
        request_url = f"{self.efetch_url}?{urlencode(params)}"
        request = Request(request_url, headers={"Accept": "application/xml"}, method="GET")
        xml_text = self._read_with_retry(request, operation="efetch").decode("utf-8", errors="replace")

        root = ET.fromstring(xml_text)
        metadata_by_pmid: dict[str, dict[str, str]] = {}
        for article in root.findall(".//PubmedArticle"):
            pmid = self._text_of(article.find(".//MedlineCitation/PMID"))
            if not pmid:
                continue
            title = self._text_of(article.find(".//ArticleTitle"))
            journal = self._text_of(article.find(".//Journal/Title"))
            doi = ""
            for article_id in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
                if article_id.attrib.get("IdType") == "doi":
                    doi = self._text_of(article_id)
                    break
            pub_date = self._extract_pub_date(article)
            abstract_parts: list[str] = []
            for abstract_node in article.findall(".//Abstract/AbstractText"):
                label = abstract_node.attrib.get("Label", "").strip()
                text = self._text_of(abstract_node)
                if not text:
                    continue
                if label:
                    abstract_parts.append(f"{label}: {text}")
                else:
                    abstract_parts.append(text)
            abstract = "\n".join(abstract_parts).strip()
            metadata_by_pmid[pmid] = {
                "pmid": pmid,
                "title": title,
                "journal": journal,
                "pub_date": pub_date,
                "doi": doi,
                "abstract": abstract,
            }
        return metadata_by_pmid

    def _base_params(self) -> dict[str, str]:
        params: dict[str, str] = {}
        if self.tool:
            params["tool"] = self.tool
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _read_with_retry(self, request: Request, *, operation: str) -> bytes:
        attempts = 2
        for attempt in range(attempts):
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    return response.read()
            except HTTPError as exc:
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if retryable and attempt + 1 < attempts:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                raise RuntimeError(f"pubmed_search {operation} failed with HTTP {exc.code}.") from exc
            except (URLError, TimeoutError) as exc:
                if attempt + 1 < attempts:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                raise RuntimeError(f"pubmed_search {operation} failed due to a network error.") from exc
        raise RuntimeError(f"pubmed_search {operation} failed after retries.")

    @staticmethod
    def _text_of(element: ET.Element | None) -> str:
        if element is None:
            return ""
        return "".join(element.itertext()).strip()

    def _extract_pub_date(self, article: ET.Element) -> str:
        year = self._text_of(article.find(".//JournalIssue/PubDate/Year"))
        month = self._text_of(article.find(".//JournalIssue/PubDate/Month"))
        day = self._text_of(article.find(".//JournalIssue/PubDate/Day"))
        medline_date = self._text_of(article.find(".//JournalIssue/PubDate/MedlineDate"))
        pub_date = "-".join([chunk for chunk in [year, month, day] if chunk]).strip("-")
        return pub_date or medline_date

    @staticmethod
    def _fallback_snippet(*, journal: str, pub_date: str, query: str) -> str:
        parts = ["No abstract available from PubMed metadata."]
        if journal:
            parts.append(f"Journal: {journal}.")
        if pub_date:
            parts.append(f"Published: {pub_date}.")
        parts.append(f"Query: {query}.")
        return " ".join(parts)
