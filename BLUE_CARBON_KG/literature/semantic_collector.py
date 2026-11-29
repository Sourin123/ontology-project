"""Semantic Scholar Academic Graph API collector for Blue Carbon literature."""
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from sqlalchemy.exc import IntegrityError

from config.database import DownloadStatus, PipelineCheckpoint, Publication, SearchLog, get_session
from literature.deduplication import normalize_doi

logger = logging.getLogger(__name__)

S2_API_BASE = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = (
    "paperId,title,abstract,authors,year,venue,journal,"
    "externalIds,openAccessPdf,isOpenAccess,citationCount"
)


class SemanticScholarCollector:
    """Collector for Semantic Scholar Academic Graph API with rate-limiting & checkpointing."""

    def __init__(self, config: Dict[str, Any], db_url: str) -> None:
        self.config = config
        self.db_url = db_url
        api_cfg = config.get("literature", {}).get("apis", {}).get("semantic_scholar", {})
        self.rate_limit = api_cfg.get("rate_limit", 1)
        self.page_size = min(int(api_cfg.get("page_size", 100)), 100)
        year_cfg = config.get("literature", {}).get("year_range", {})
        self.year_start = year_cfg.get("start", 2000)
        self.year_end = year_cfg.get("end", 2026)

        self.session = requests.Session()
        self.session.headers["User-Agent"] = "BlueCarbonKG/1.0"
        api_key = os.getenv("S2_API_KEY")
        if api_key:
            self.session.headers["x-api-key"] = api_key
        self._last_request_time = 0.0

    def _rate_limit_wait(self) -> None:
        if self.rate_limit <= 0:
            return
        min_interval = 1.0 / self.rate_limit
        elapsed = time.time() - self._last_request_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._last_request_time = time.time()

    def _request_with_retry(self, url: str, params: dict, retries: int = 3) -> Optional[dict]:
        backoff = 2.0
        for attempt in range(retries):
            self._rate_limit_wait()
            try:
                resp = self.session.get(url, params=params, timeout=30)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", backoff))
                    logger.warning("Semantic Scholar rate-limited; sleeping %ds...", retry_after)
                    time.sleep(retry_after)
                    backoff *= 2
                    continue
                logger.warning("Semantic Scholar returned %s", resp.status_code)
                if resp.status_code >= 500 and attempt < retries - 1:
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                return None
            except requests.exceptions.RequestException as exc:
                logger.warning("Semantic Scholar request failed: %s", exc)
                if attempt < retries - 1:
                    time.sleep(backoff)
                    backoff *= 2
        return None

    def fetch_page(self, query: str, offset: int = 0, limit: Optional[int] = None) -> Tuple[List[dict], int]:
        params = {
            "query": query,
            "offset": offset,
            "limit": min(self.page_size, limit) if limit else self.page_size,
            "fields": S2_FIELDS,
            "year": f"{self.year_start}-{self.year_end}",
        }
        data = self._request_with_retry(f"{S2_API_BASE}/paper/search", params, retries=2 if not os.getenv("S2_API_KEY") else 3)
        if not data:
            return [], 0
        return data.get("data", []), int(data.get("total", 0))

    def parse_work(self, paper: dict, search_query: str = "") -> Optional[dict]:
        if not paper or not paper.get("title"):
            return None

        ext_ids = paper.get("externalIds") or {}
        doi = normalize_doi(ext_ids.get("DOI"))
        authors = [a.get("name", "") for a in (paper.get("authors") or []) if a.get("name")]
        journal_info = paper.get("journal") or {}
        journal = journal_info.get("name") or paper.get("venue") or ""
        oa_pdf = paper.get("openAccessPdf") or {}
        pdf_url = oa_pdf.get("url") or ""
        is_oa = bool(paper.get("isOpenAccess", False) or pdf_url)

        return {
            "doi": doi,
            "title": paper["title"].strip(),
            "authors": authors,
            "year": paper.get("year"),
            "journal": journal,
            "abstract": paper.get("abstract") or "",
            "source_url": pdf_url or (f"https://doi.org/{doi}" if doi else ""),
            "open_access": is_oa,
            "license_status": "open" if is_oa else "unknown",
            "cited_by_count": paper.get("citationCount", 0),
            "search_query": search_query,
        }

    def search(self, query: str, ecosystem: str = "all") -> List[dict]:
        papers, _ = self.fetch_page(query, offset=0)
        parsed = []
        for p in papers:
            item = self.parse_work(p, query)
            if item:
                parsed.append(item)
        return parsed

    @staticmethod
    def _build_queries(ecosystem: str) -> List[str]:
        query_map = {
            "mangrove": ["mangrove blue carbon", "mangrove carbon stock", "mangrove soil organic carbon"],
            "seagrass": ["seagrass blue carbon", "seagrass carbon stock", "seagrass carbon sequestration"],
            "salt_marsh": ["salt marsh blue carbon", "salt marsh carbon stock", "tidal wetland carbon"],
            "cross_ecosystem": ["blue carbon ecosystems", "coastal wetland carbon stock"],
        }
        return query_map.get(ecosystem, ["blue carbon"])

    def collect(
        self,
        ecosystem: str = "mangrove",
        limit: Optional[int] = None,
        dry_run: bool = False,
        resume: bool = False,
    ) -> int:
        queries = self._build_queries(ecosystem)
        target = limit if limit is not None else self.config.get("literature", {}).get("targets", {}).get(ecosystem, 250)
        total_added = 0

        consecutive_empty = 0
        for query_text in queries:
            if total_added >= target:
                break
            offset = self._load_offset(query_text) if resume else 0
            while total_added < target:
                papers, total_avail = self.fetch_page(query_text, offset=offset, limit=max(1, target - total_added))
                if not papers:
                    consecutive_empty += 1
                    break
                consecutive_empty = 0
                if dry_run:
                    logger.info("[DRY RUN] Semantic Scholar '%s': %d results (total=%d)", query_text, len(papers), total_avail)
                    total_added += len(papers)
                    break

                for paper in papers:
                    if total_added >= target:
                        break
                    parsed = self.parse_work(paper, query_text)
                    if parsed and self._save_publication(parsed, ecosystem, query_text):
                        total_added += 1

                offset += len(papers)
                self._save_offset(query_text, offset, total_added)
                self._log_search(query_text, ecosystem, total_avail, offset // max(1, self.page_size))
                if offset >= total_avail:
                    break
            if consecutive_empty >= 2 and not os.getenv("S2_API_KEY"):
                logger.warning("Semantic Scholar unavailable/rate-limited without S2_API_KEY; skipping remaining S2 queries.")
                break

        return total_added

    def _save_publication(self, pub_data: dict, ecosystem: str, query_text: str) -> bool:
        try:
            with get_session(self.db_url) as session:
                if pub_data.get("doi"):
                    if session.query(Publication).filter_by(doi=pub_data["doi"]).first():
                        return False
                pub = Publication(
                    doi=pub_data.get("doi"),
                    title=pub_data["title"],
                    year=pub_data.get("year"),
                    journal=pub_data.get("journal"),
                    abstract=pub_data.get("abstract"),
                    source_url=pub_data.get("source_url"),
                    open_access=pub_data.get("open_access", False),
                    license_status=pub_data.get("license_status"),
                    cited_by_count=pub_data.get("cited_by_count"),
                    source_api="semantic_scholar",
                    search_query=query_text,
                    ecosystem=ecosystem,
                    download_status=DownloadStatus.pending,
                )
                pub.set_authors(pub_data.get("authors", []))
                session.add(pub)
            return True
        except IntegrityError:
            return False
        except Exception as exc:
            logger.error("Failed saving S2 publication: %s", exc)
            return False

    def _log_search(self, query: str, ecosystem: str, total_count: int, page: int) -> None:
        with get_session(self.db_url) as session:
            session.add(
                SearchLog(
                    api_source="semantic_scholar",
                    query_text=query,
                    ecosystem=ecosystem,
                    results_count=total_count,
                    page=page,
                )
            )

    def _save_offset(self, query: str, offset: int, count: int) -> None:
        with get_session(self.db_url) as session:
            key = f"s2:{query[:40]}"
            cp = session.query(PipelineCheckpoint).filter_by(stage=key).first()
            if cp is None:
                cp = PipelineCheckpoint(stage=key, status="running")
                session.add(cp)
            cp.last_processed_id = offset
            cp.processed_items = count

    def _load_offset(self, query: str) -> int:
        with get_session(self.db_url) as session:
            cp = session.query(PipelineCheckpoint).filter_by(stage=f"s2:{query[:40]}").first()
            return cp.last_processed_id or 0 if cp else 0
