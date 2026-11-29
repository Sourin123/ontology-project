"""OpenAlex API collector for blue carbon literature."""
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Optional, Dict, List, Any

import requests
import yaml
from tqdm import tqdm

from config.database import get_session, Publication, SearchLog, PipelineCheckpoint

logger = logging.getLogger(__name__)


def normalize_doi(doi: str) -> Optional[str]:
    """Normalize a DOI to a canonical format."""
    if not doi:
        return None
    doi = doi.strip()
    # Remove URL prefixes
    for prefix in ["https://doi.org/", "http://doi.org/", "http://dx.doi.org/",
                    "https://dx.doi.org/", "doi:"]:
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
    return doi.lower().strip()


def reconstruct_abstract(inverted_index: dict) -> str:
    """Reconstruct abstract from OpenAlex inverted index format."""
    if not inverted_index:
        return ""
    # Build word position mapping
    word_positions = []
    for word, positions in inverted_index.items():
        for pos in positions:
            word_positions.append((pos, word))
    word_positions.sort(key=lambda x: x[0])
    return " ".join(word for _, word in word_positions)


class OpenAlexCollector:
    """Collector for OpenAlex scholarly data API."""
    
    BASE_URL = "https://api.openalex.org"
    
    def __init__(self, config: dict, db_url: str):
        self.config = config
        self.db_url = db_url
        self.email = os.getenv("OPENALEX_EMAIL", "")
        api_config = config.get("literature", {}).get("apis", {}).get("openalex", {})
        self.rate_limit = api_config.get("rate_limit", 10)
        self.page_size = api_config.get("page_size", 50)
        self.year_start = config.get("literature", {}).get("year_range", {}).get("start", 2000)
        self.year_end = config.get("literature", {}).get("year_range", {}).get("end", 2026)
        
        self.session = requests.Session()
        if self.email:
            self.session.headers["User-Agent"] = f"BlueCarbonKG/1.0 (mailto:{self.email})"
        
        # Load search queries
        queries_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "config", "search_queries.yaml"
        )
        if os.path.exists(queries_path):
            with open(queries_path, "r") as f:
                self.search_config = yaml.safe_load(f)
        else:
            self.search_config = {}
        
        self._last_request_time = 0
    
    def _rate_limit_wait(self):
        """Wait to respect rate limit."""
        if self.rate_limit <= 0:
            return
        min_interval = 1.0 / self.rate_limit
        elapsed = time.time() - self._last_request_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self._last_request_time = time.time()
    
    def _make_request(self, url: str, params: dict, retries: int = 3) -> Optional[dict]:
        """Make an API request with retry logic."""
        for attempt in range(retries):
            self._rate_limit_wait()
            try:
                response = self.session.get(url, params=params, timeout=30)
                if response.status_code == 200:
                    return response.json()
                elif response.status_code == 429:
                    wait_time = 2 ** (attempt + 1)
                    logger.warning(f"Rate limited, waiting {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    logger.warning(f"OpenAlex API returned {response.status_code}: {response.text[:200]}")
                    if attempt < retries - 1:
                        time.sleep(2 ** attempt)
            except requests.exceptions.RequestException as e:
                logger.error(f"Request failed (attempt {attempt+1}/{retries}): {e}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
        return None
    
    def _build_queries(self, ecosystem: str) -> List[str]:
        """Build search queries for an ecosystem."""
        combinations = self.search_config.get("query_combinations", {}).get(ecosystem, [])
        queries = []
        
        for combo in combinations:
            eco_terms = combo.get("ecosystem", [])
            carbon_terms = combo.get("carbon", [])
            env_terms = combo.get("environmental", [])
            
            # Combine ecosystem with carbon terms
            for eco in eco_terms:
                for carbon in carbon_terms:
                    queries.append(f"{eco} {carbon}")
                for env in env_terms:
                    queries.append(f"{eco} {env}")
        
        # Fallback: basic queries if no combinations defined
        if not queries:
            eco_keywords = self.search_config.get("ecosystem_keywords", ["blue carbon"])
            carbon_keywords = self.search_config.get("carbon_keywords", ["carbon stock"])
            for eco in eco_keywords[:3]:
                for carbon in carbon_keywords[:3]:
                    queries.append(f"{eco} {carbon}")
        
        return queries
    
    def _parse_work(self, work: dict) -> Optional[dict]:
        """Parse an OpenAlex work record into a publication dict."""
        try:
            doi = normalize_doi(work.get("doi", ""))
            title = work.get("title", "")
            if not title:
                return None
            
            # Authors
            authors = []
            for authorship in work.get("authorships", []):
                author = authorship.get("author", {})
                name = author.get("display_name", "")
                if name:
                    authors.append(name)
            
            # Journal
            primary_loc = work.get("primary_location", {}) or {}
            source = primary_loc.get("source", {}) or {}
            journal = source.get("display_name", "")
            
            # Abstract
            abstract = ""
            abstract_idx = work.get("abstract_inverted_index")
            if abstract_idx:
                abstract = reconstruct_abstract(abstract_idx)
            
            # Open access: prefer best_oa_location.pdf_url, then oa_url, then locations
            oa_info = work.get("open_access", {}) or {}
            best_loc = work.get("best_oa_location", {}) or {}
            is_oa = oa_info.get("is_oa", False)
            oa_url = best_loc.get("pdf_url") or oa_info.get("oa_url") or ""
            if not oa_url:
                for loc in work.get("locations", []) or []:
                    if loc.get("is_oa") and loc.get("pdf_url"):
                        oa_url = loc["pdf_url"]
                        break
            
            return {
                "doi": doi,
                "title": title,
                "authors": authors,
                "year": work.get("publication_year"),
                "journal": journal,
                "abstract": abstract,
                "source_url": oa_url or work.get("doi", ""),
                "open_access": is_oa,
                "license_status": oa_info.get("oa_status", "unknown"),
                "openalex_id": work.get("id", ""),
                "cited_by_count": work.get("cited_by_count", 0),
            }
        except Exception as e:
            logger.error(f"Error parsing work: {e}")
            return None
    
    def collect(self, ecosystem: str = "mangrove", limit: Optional[int] = None,
                dry_run: bool = False, resume: bool = False) -> int:
        """Collect publications for an ecosystem.
        
        Returns:
            Number of new publications added.
        """
        queries = self._build_queries(ecosystem)
        total_added = 0
        target = limit or self.config.get("literature", {}).get("targets", {}).get(ecosystem, 250)
        
        logger.info(f"Searching OpenAlex for '{ecosystem}' ({len(queries)} queries, target: {target})")
        
        for query_text in queries:
            if total_added >= target:
                break
            
            remaining = target - total_added
            added = self._search_query(
                query_text=query_text,
                ecosystem=ecosystem,
                limit=min(remaining, self.page_size * 5),
                dry_run=dry_run,
                resume=resume,
            )
            total_added += added
            
            logger.info(f"Query '{query_text}': +{added} records (total: {total_added})")
        
        return total_added
    
    def _search_query(self, query_text: str, ecosystem: str,
                      limit: int = 250, dry_run: bool = False, resume: bool = False) -> int:
        """Execute a single search query with pagination."""
        added = 0
        cursor = "*"
        cp_stage = f"openalex:{ecosystem}:{query_text[:40]}"
        if resume and not dry_run:
            with get_session(self.db_url) as session:
                cp = session.query(PipelineCheckpoint).filter_by(stage=cp_stage).first()
                if cp and cp.error_details:
                    cursor = cp.error_details
                    logger.info("Resuming OpenAlex '%s' from saved cursor", query_text)
        
        page_size = min(self.page_size, max(1, limit))
        params = {
            "search": query_text,
            "filter": f"publication_year:{self.year_start}-{self.year_end},type:article",
            "per_page": page_size,
            "cursor": cursor,
            "select": "id,doi,title,publication_year,authorships,primary_location,"
                      "best_oa_location,locations,abstract_inverted_index,open_access,cited_by_count,type"
        }
        
        if self.email:
            params["mailto"] = self.email
        
        pages_fetched = 0
        max_pages = (limit // self.page_size) + 1
        
        while added < limit and pages_fetched < max_pages:
            data = self._make_request(f"{self.BASE_URL}/works", params)
            if not data or "results" not in data:
                break
            
            results = data["results"]
            if not results:
                break
            
            # Log search
            meta = data.get("meta", {})
            
            if dry_run:
                logger.info(f"[DRY RUN] Would process {len(results)} results "
                           f"(total available: {meta.get('count', '?')})")
                added += len(results)
            else:
                for work in results:
                    pub_data = self._parse_work(work)
                    if pub_data:
                        if self._save_publication(pub_data, ecosystem, query_text):
                            added += 1
                
                # Log the search
                with get_session(self.db_url) as session:
                    search_log = SearchLog(
                        api_source="openalex",
                        query_text=query_text,
                        ecosystem=ecosystem,
                        results_count=meta.get("count", 0),
                        page=pages_fetched + 1,
                        cursor=cursor
                    )
                    session.add(search_log)
            
            # Next page
            next_cursor = meta.get("next_cursor")
            if not next_cursor:
                break
            
            params["cursor"] = next_cursor
            cursor = next_cursor
            pages_fetched += 1
            if not dry_run:
                with get_session(self.db_url) as session:
                    cp = session.query(PipelineCheckpoint).filter_by(stage=cp_stage).first()
                    if cp is None:
                        cp = PipelineCheckpoint(stage=cp_stage, status="running")
                        session.add(cp)
                    cp.processed_items = added
                    cp.error_details = next_cursor
        
        return added
    
    def _save_publication(self, pub_data: dict, ecosystem: str, query_text: str) -> bool:
        """Save a publication to the database if it doesn't already exist."""
        try:
            with get_session(self.db_url) as session:
                # Check for existing DOI
                if pub_data.get("doi"):
                    existing = session.query(Publication).filter_by(
                        doi=pub_data["doi"]
                    ).first()
                    if existing:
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
                    openalex_id=pub_data.get("openalex_id"),
                    cited_by_count=pub_data.get("cited_by_count"),
                    source_api="openalex",
                    search_query=query_text,
                    ecosystem=ecosystem,
                    download_status="pending"
                )
                pub.set_authors(pub_data.get("authors", []))
                session.add(pub)
                return True
        except Exception as e:
            logger.error(f"Failed to save publication: {e}")
            return False
