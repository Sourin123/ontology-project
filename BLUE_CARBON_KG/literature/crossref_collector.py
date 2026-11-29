"""Crossref API collector for blue carbon literature."""
import logging
import os
import time
from typing import Optional, List

import requests
import yaml

from config.database import get_session, Publication, SearchLog
from literature.openalex_collector import normalize_doi

logger = logging.getLogger(__name__)


class CrossrefCollector:
    """Collector for Crossref scholarly metadata API."""
    
    BASE_URL = "https://api.crossref.org"
    
    def __init__(self, config: dict, db_url: str):
        self.config = config
        self.db_url = db_url
        self.email = os.getenv("CROSSREF_EMAIL", "")
        api_config = config.get("literature", {}).get("apis", {}).get("crossref", {})
        self.rate_limit = api_config.get("rate_limit", 5)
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
        """Respect API rate limits."""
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
                    logger.warning(f"Crossref API returned {response.status_code}")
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
            
            for eco in eco_terms:
                for carbon in carbon_terms:
                    queries.append(f"{eco} {carbon}")
                for env in env_terms:
                    queries.append(f"{eco} {env}")
        
        if not queries:
            queries = ["blue carbon mangrove", "blue carbon seagrass", "blue carbon salt marsh"]
        
        return queries
    
    def _parse_work(self, item: dict) -> Optional[dict]:
        """Parse a Crossref work item into a publication dict."""
        try:
            doi = normalize_doi(item.get("DOI", ""))
            
            # Title
            titles = item.get("title", [])
            title = titles[0] if titles else ""
            if not title:
                return None
            
            # Authors
            authors = []
            for author in item.get("author", []):
                given = author.get("given", "")
                family = author.get("family", "")
                name = f"{given} {family}".strip()
                if name:
                    authors.append(name)
            
            # Year
            date_parts = item.get("published-print", item.get("published-online", {}))
            year = None
            if date_parts and "date-parts" in date_parts:
                parts = date_parts["date-parts"]
                if parts and parts[0]:
                    year = parts[0][0]
            
            # Journal
            journal_titles = item.get("container-title", [])
            journal = journal_titles[0] if journal_titles else ""
            
            # Abstract
            abstract = item.get("abstract", "")
            # Clean HTML from Crossref abstracts
            if abstract:
                import re
                abstract = re.sub(r"<[^>]+>", "", abstract).strip()
            
            # Open access
            license_info = item.get("license", [])
            is_oa = False
            license_url = ""
            for lic in license_info:
                url = lic.get("URL", "")
                if "creativecommons" in url.lower():
                    is_oa = True
                    license_url = url
                    break
            
            # Links
            links = item.get("link", [])
            source_url = ""
            for link in links:
                if link.get("content-type") == "application/pdf":
                    source_url = link.get("URL", "")
                    break
            if not source_url and doi:
                source_url = f"https://doi.org/{doi}"
            
            return {
                "doi": doi,
                "title": title,
                "authors": authors,
                "year": year,
                "journal": journal,
                "abstract": abstract,
                "source_url": source_url,
                "open_access": is_oa,
                "license_status": license_url or "unknown",
                "cited_by_count": item.get("is-referenced-by-count", 0),
            }
        except Exception as e:
            logger.error(f"Error parsing Crossref item: {e}")
            return None
    
    def collect(self, ecosystem: str = "mangrove", limit: Optional[int] = None,
                dry_run: bool = False, resume: bool = False) -> int:
        """Collect publications for an ecosystem from Crossref."""
        queries = self._build_queries(ecosystem)
        total_added = 0
        target = (
            limit if limit is not None
            else self.config.get("literature", {}).get("targets", {}).get(ecosystem, 250) // 2
        )
        if target <= 0:
            return 0
        
        logger.info(f"Searching Crossref for '{ecosystem}' ({len(queries)} queries, target: {target})")
        
        for query_text in queries:
            if total_added >= target:
                break
            
            remaining = target - total_added
            added = self._search_query(
                query_text=query_text,
                ecosystem=ecosystem,
                limit=min(remaining, self.page_size * 3),
                dry_run=dry_run
            )
            total_added += added
            logger.info(f"Query '{query_text}': +{added} records (total: {total_added})")
        
        return total_added
    
    def _search_query(self, query_text: str, ecosystem: str,
                      limit: int = 100, dry_run: bool = False) -> int:
        """Execute a single search query with pagination."""
        added = 0
        offset = 0
        
        while added < limit:
            params = {
                "query.bibliographic": query_text,
                "filter": f"from-pub-date:{self.year_start},until-pub-date:{self.year_end},type:journal-article",
                "rows": min(self.page_size, limit - added),
                "offset": offset,
                "select": "DOI,title,author,published-print,published-online,"
                          "container-title,abstract,license,link,is-referenced-by-count"
            }
            
            if self.email:
                params["mailto"] = self.email
            
            data = self._make_request(f"{self.BASE_URL}/works", params)
            if not data or "message" not in data:
                break
            
            message = data["message"]
            items = message.get("items", [])
            
            if not items:
                break
            
            total_results = message.get("total-results", 0)
            
            if dry_run:
                logger.info(f"[DRY RUN] Would process {len(items)} results "
                           f"(total: {total_results})")
                added += len(items)
            else:
                for item in items:
                    pub_data = self._parse_work(item)
                    if pub_data:
                        if self._save_publication(pub_data, ecosystem, query_text):
                            added += 1
                
                # Log the search
                with get_session(self.db_url) as session:
                    search_log = SearchLog(
                        api_source="crossref",
                        query_text=query_text,
                        ecosystem=ecosystem,
                        results_count=total_results,
                        page=offset // self.page_size + 1
                    )
                    session.add(search_log)
            
            offset += self.page_size
            if offset >= total_results:
                break
        
        return added
    
    def _save_publication(self, pub_data: dict, ecosystem: str, query_text: str) -> bool:
        """Save a publication to the database if it doesn't already exist."""
        try:
            with get_session(self.db_url) as session:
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
                    cited_by_count=pub_data.get("cited_by_count"),
                    source_api="crossref",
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
