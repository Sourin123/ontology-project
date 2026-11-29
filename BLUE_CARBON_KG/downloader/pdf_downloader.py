"""PDF download manager with validation, SHA-256 checksums, metadata persistence, and resume support."""
import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from tqdm import tqdm

from config.database import DownloadStatus, Publication, get_session
from downloader.oa_resolver import OAResolver

logger = logging.getLogger(__name__)


class PDFDownloader:
    """Download legally open-access PDFs sequentially with validation and resumption."""

    PDF_MAGIC_BYTES = b"%PDF"

    def __init__(self, config: Dict[str, Any], db_url: str) -> None:
        self.config = config
        self.db_url = db_url
        dl_config = config.get("download", {})
        self.max_retries = dl_config.get("max_retries", 3)
        self.retry_backoff = dl_config.get("retry_backoff_factor", 2)
        self.timeout = dl_config.get("timeout", 60)
        self.chunk_size = dl_config.get("chunk_size", 8192)
        self.min_pdf_size = dl_config.get("min_pdf_size", 1024)
        self.max_pdf_size = dl_config.get("max_pdf_size", 100 * 1024 * 1024)

        self.resolver = OAResolver()
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "BlueCarbonKG/1.0"

    def download(self, url: str, doi: str, output_dir: str) -> Optional[Dict[str, Any]]:
        """Download a single PDF, verify %PDF magic bytes, and compute SHA-256 checksum."""
        os.makedirs(output_dir, exist_ok=True)

        if doi:
            safe_doi = re.sub(r"[^\w\-.]", "_", doi)
            filename = f"{safe_doi}.pdf"
        else:
            url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:16]
            filename = f"paper_{url_hash}.pdf"

        filepath = os.path.join(output_dir, filename)

        if os.path.exists(filepath) and self._validate_pdf(filepath):
            return {
                "file_path": filepath,
                "file_size": os.path.getsize(filepath),
                "sha256": self._compute_checksum(filepath),
                "success": True,
                "skipped": True,
            }

        for attempt in range(self.max_retries):
            try:
                response = self.session.get(
                    url, stream=True, timeout=self.timeout, allow_redirects=True
                )
                if response.status_code != 200:
                    logger.warning("HTTP %s for %s", response.status_code, url)
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_backoff ** attempt)
                    continue

                content_type = (response.headers.get("Content-Type") or "").lower()
                if "text/html" in content_type and "pdf" not in content_type:
                    logger.warning("Received HTML instead of PDF for %s", url)
                    return None

                content_len = int(response.headers.get("content-length", 0) or 0)
                if content_len > self.max_pdf_size:
                    logger.warning("PDF too large (%d bytes): %s", content_len, url)
                    return None

                temp_path = filepath + ".tmp"
                downloaded = 0
                hasher = hashlib.sha256()

                with open(temp_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=self.chunk_size):
                        if chunk:
                            f.write(chunk)
                            hasher.update(chunk)
                            downloaded += len(chunk)

                if downloaded < self.min_pdf_size:
                    os.remove(temp_path)
                    return None

                with open(temp_path, "rb") as f:
                    magic = f.read(4)
                if magic != self.PDF_MAGIC_BYTES:
                    logger.warning("Invalid PDF magic bytes (%r) for %s", magic, url)
                    os.remove(temp_path)
                    return None

                if os.path.exists(filepath):
                    os.remove(filepath)
                os.rename(temp_path, filepath)

                return {
                    "file_path": filepath,
                    "file_size": downloaded,
                    "sha256": hasher.hexdigest(),
                    "success": True,
                    "skipped": False,
                }
            except requests.exceptions.RequestException as exc:
                logger.error("Download error (attempt %d): %s", attempt + 1, exc)
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_backoff ** attempt)
            except Exception as exc:
                logger.error("Unexpected download error for %s: %s", url, exc)
                return None

        return None

    def download_batch(
        self,
        output_dir: str,
        limit: Optional[int] = None,
        resume: bool = True,
        dry_run: bool = False,
    ) -> Dict[str, int]:
        """Download eligible open-access PDFs and persist metadata records."""
        stats = {"attempted": 0, "downloaded": 0, "failed": 0, "skipped": 0, "metadata_only": 0}
        metadata_dir = os.path.join(Path(output_dir).parent, "metadata")
        os.makedirs(metadata_dir, exist_ok=True)

        # Extract plain dicts inside session so ORM detachment never occurs
        pub_items: List[Dict[str, Any]] = []
        with get_session(self.db_url) as session:
            query = session.query(Publication).filter(
                Publication.is_duplicate == False,
            )
            if resume:
                query = query.filter(
                    Publication.download_status.in_([DownloadStatus.pending, DownloadStatus.failed])
                )
            rows = query.limit(limit).all() if limit else query.all()
            for pub in rows:
                pub_items.append({
                    "id": pub.id,
                    "doi": pub.doi,
                    "title": pub.title,
                    "authors": pub.get_authors(),
                    "year": pub.year,
                    "journal": pub.journal,
                    "abstract": pub.abstract,
                    "source_url": pub.source_url,
                    "open_access": bool(pub.open_access),
                    "license_status": pub.license_status,
                })

        logger.info("Found %d publications for PDF resolution/download", len(pub_items))
        if dry_run:
            stats["attempted"] = len(pub_items)
            return stats

        for item in tqdm(pub_items, desc="Downloading PDFs"):
            stats["attempted"] += 1
            resolved = self.resolver.resolve(
                doi=item["doi"],
                source_url=item["source_url"] or "",
                is_oa=item["open_access"],
            )

            if not resolved or not resolved.get("url"):
                self._update_status(item["id"], DownloadStatus.metadata_only)
                self._write_metadata_snapshot(metadata_dir, item, status=DownloadStatus.metadata_only)
                stats["metadata_only"] += 1
                continue

            dl_res = self.download(resolved["url"], item["doi"] or "", output_dir)
            if dl_res and dl_res.get("success"):
                now = datetime.now(timezone.utc)
                with get_session(self.db_url) as session:
                    p = session.get(Publication, item["id"])
                    if p:
                        p.download_status = DownloadStatus.downloaded
                        p.pdf_path = dl_res["file_path"]
                        p.sha256_checksum = dl_res["sha256"]
                        p.download_date = now
                        p.license_status = resolved.get("license") or p.license_status
                        p.source_url = resolved["url"]

                self._write_metadata_snapshot(
                    metadata_dir,
                    item,
                    status=DownloadStatus.downloaded,
                    pdf_path=dl_res["file_path"],
                    sha256=dl_res["sha256"],
                    download_date=now.isoformat(),
                    license_status=resolved.get("license"),
                )
                if dl_res.get("skipped"):
                    stats["skipped"] += 1
                else:
                    stats["downloaded"] += 1
            else:
                self._update_status(item["id"], DownloadStatus.failed)
                self._write_metadata_snapshot(metadata_dir, item, status=DownloadStatus.failed)
                stats["failed"] += 1

            time.sleep(1)

        return stats

    def _update_status(self, pub_id: int, status: str) -> None:
        with get_session(self.db_url) as session:
            p = session.get(Publication, pub_id)
            if p:
                p.download_status = status

    @staticmethod
    def _write_metadata_snapshot(
        metadata_dir: str,
        item: Dict[str, Any],
        status: str,
        pdf_path: Optional[str] = None,
        sha256: Optional[str] = None,
        download_date: Optional[str] = None,
        license_status: Optional[str] = None,
    ) -> None:
        slug = re.sub(r"[^\w\-.]", "_", item["doi"]) if item.get("doi") else f"pub_{item['id']}"
        payload = {
            **item,
            "download_status": status,
            "pdf_path": pdf_path,
            "sha256_checksum": sha256,
            "download_date": download_date,
            "license_status": license_status or item.get("license_status"),
        }
        with open(os.path.join(metadata_dir, f"{slug}.json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def _validate_pdf(self, filepath: str) -> bool:
        try:
            if os.path.getsize(filepath) < self.min_pdf_size:
                return False
            with open(filepath, "rb") as f:
                return f.read(4) == self.PDF_MAGIC_BYTES
        except Exception:
            return False

    @staticmethod
    def _compute_checksum(filepath: str) -> str:
        hasher = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
