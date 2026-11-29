"""Open Access URL resolver following legal OA repository order."""
import logging
import os
from typing import Any, Dict, Optional

import requests

from literature.deduplication import normalize_doi

logger = logging.getLogger(__name__)


class OAResolver:
    """Resolve legally open-access PDF URLs without bypassing paywalls or authentication.

    Preferred resolution order:
    1. OpenAlex open-access locations (best_oa_location / oa_locations / known OA PDF URL)
    2. Publisher-authorized open-access PDFs (Unpaywall publisher location / Crossref OA link)
    3. Institutional repositories (Unpaywall / OpenAlex repository locations & Semantic Scholar OA PDF)
    4. Author manuscripts legally deposited in repositories (acceptedVersion / submittedVersion)
    """

    def __init__(self, email: str = "") -> None:
        self.email = email or os.getenv("OPENALEX_EMAIL", "") or os.getenv("UNPAYWALL_EMAIL", "")
        self.session = requests.Session()
        ua = f"BlueCarbonKG/1.0 (mailto:{self.email})" if self.email else "BlueCarbonKG/1.0"
        self.session.headers["User-Agent"] = ua

    def resolve(
        self,
        doi: Optional[str],
        source_url: str = "",
        is_oa: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Resolve a legal OA PDF URL for *doi* or *source_url*."""
        if not doi and not source_url:
            return None

        norm_doi = normalize_doi(doi) if doi else None

        # 0. Direct PDF URL already discovered during metadata collection
        if source_url and source_url.lower().endswith(".pdf"):
            if self._check_pdf_url(source_url):
                return {"url": source_url, "source": "known_oa", "license": "unknown", "is_oa": is_oa}

        # 1. OpenAlex OA locations (primary)
        if norm_doi:
            oa_res = self._try_openalex_locations(norm_doi)
            if oa_res:
                return oa_res

        # 2-4. Unpaywall (publisher OA -> institutional repository -> author manuscript)
        if norm_doi:
            upw_res = self._try_unpaywall(norm_doi)
            if upw_res:
                return upw_res

        # 3b. Semantic Scholar openAccessPdf fallback
        if norm_doi:
            s2_res = self._try_semantic_scholar(norm_doi)
            if s2_res:
                return s2_res

        # 5. Direct source URL if it serves application/pdf
        if source_url and self._check_pdf_url(source_url):
            return {"url": source_url, "source": "direct_pdf", "license": "unknown", "is_oa": is_oa}

        return None

    def _try_openalex_locations(self, doi: str) -> Optional[Dict[str, Any]]:
        try:
            params = {"select": "open_access,best_oa_location,locations"}
            if self.email:
                params["mailto"] = self.email
            resp = self.session.get(f"https://api.openalex.org/works/doi:{doi}", params=params, timeout=15)
            if resp.status_code != 200:
                return None
            data = resp.json()
            best = data.get("best_oa_location") or {}
            best_pdf = best.get("pdf_url")
            if best_pdf:
                return {
                    "url": best_pdf,
                    "source": "openalex_best_oa",
                    "license": best.get("license") or "unknown",
                    "is_oa": True,
                }

            # Prioritize publisher OA, then repository, then author manuscript
            locations = data.get("locations") or []
            ranked = sorted(
                [loc for loc in locations if loc.get("is_oa") and loc.get("pdf_url")],
                key=lambda l: (
                    0 if (l.get("source") or {}).get("type") == "journal" else
                    1 if (l.get("source") or {}).get("type") == "repository" else 2
                ),
            )
            if ranked:
                loc = ranked[0]
                return {
                    "url": loc["pdf_url"],
                    "source": "openalex_location",
                    "license": loc.get("license") or "unknown",
                    "is_oa": True,
                }
        except Exception as exc:
            logger.debug("OpenAlex OA lookup failed for %s: %s", doi, exc)
        return None

    def _try_unpaywall(self, doi: str) -> Optional[Dict[str, Any]]:
        if not self.email:
            return None
        try:
            resp = self.session.get(
                f"https://api.unpaywall.org/v2/{doi}",
                params={"email": self.email},
                timeout=15,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            if not data.get("is_oa"):
                return None

            locations = data.get("oa_locations") or []
            # Rank: publisher OA -> repository published -> accepted/submitted author manuscript
            def rank_loc(loc: dict) -> int:
                host = (loc.get("host_type") or "").lower()
                ver = (loc.get("version") or "").lower()
                if host == "publisher":
                    return 0
                if host == "repository" and ver == "publishedversion":
                    return 1
                if host == "repository":
                    return 2
                return 3

            pdf_locs = sorted(
                [l for l in locations if l.get("url_for_pdf")],
                key=rank_loc,
            )
            if pdf_locs:
                chosen = pdf_locs[0]
                return {
                    "url": chosen["url_for_pdf"],
                    "source": f"unpaywall_{chosen.get('host_type', 'oa')}",
                    "license": chosen.get("license") or "unknown",
                    "is_oa": True,
                }
        except Exception as exc:
            logger.debug("Unpaywall lookup failed for %s: %s", doi, exc)
        return None

    def _try_semantic_scholar(self, doi: str) -> Optional[Dict[str, Any]]:
        try:
            resp = self.session.get(
                f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}",
                params={"fields": "isOpenAccess,openAccessPdf"},
                timeout=15,
            )
            if resp.status_code != 200:
                return None
            data = resp.json()
            oa_pdf = data.get("openAccessPdf") or {}
            url = oa_pdf.get("url")
            if url:
                return {
                    "url": url,
                    "source": "semantic_scholar_oa",
                    "license": oa_pdf.get("license") or "unknown",
                    "is_oa": bool(data.get("isOpenAccess", True)),
                }
        except Exception as exc:
            logger.debug("Semantic Scholar OA lookup failed for %s: %s", doi, exc)
        return None

    def _check_pdf_url(self, url: str) -> bool:
        try:
            resp = self.session.head(url, allow_redirects=True, timeout=10)
            ctype = (resp.headers.get("Content-Type") or "").lower()
            return resp.status_code == 200 and ("application/pdf" in ctype or url.lower().endswith(".pdf"))
        except Exception:
            return False

    def get_pdf_url(self, publication_or_dict) -> Optional[str]:
        """Get legal OA PDF URL from a Publication ORM instance or metadata dict."""
        if isinstance(publication_or_dict, dict):
            doi = publication_or_dict.get("doi")
            source_url = publication_or_dict.get("source_url") or ""
            is_oa = bool(publication_or_dict.get("open_access", False))
        else:
            doi = publication_or_dict.doi
            source_url = publication_or_dict.source_url or ""
            is_oa = bool(publication_or_dict.open_access or False)

        result = self.resolve(doi=doi, source_url=source_url, is_oa=is_oa)
        return result["url"] if result else None
