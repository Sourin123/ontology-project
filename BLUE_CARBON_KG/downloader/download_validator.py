"""Download validation utilities."""
import hashlib
import logging
import os
from typing import Dict

from config.database import get_session, Publication

logger = logging.getLogger(__name__)


def compute_checksum(filepath: str) -> str:
    """Compute SHA-256 checksum of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_pdf(filepath: str) -> Dict:
    """Validate a PDF file.
    
    Returns dict with: valid, file_size, page_count, errors
    """
    result = {"valid": False, "file_size": 0, "page_count": 0, "errors": []}
    
    if not os.path.exists(filepath):
        result["errors"].append("File not found")
        return result
    
    result["file_size"] = os.path.getsize(filepath)
    
    if result["file_size"] < 1024:
        result["errors"].append(f"File too small ({result['file_size']} bytes)")
        return result
    
    # Check magic bytes
    with open(filepath, "rb") as f:
        magic = f.read(4)
    if magic != b"%PDF":
        result["errors"].append(f"Invalid magic bytes: {magic}")
        return result
    
    # Try to get page count with PyMuPDF
    try:
        import fitz  # pymupdf
        doc = fitz.open(filepath)
        result["page_count"] = len(doc)
        doc.close()
        
        if result["page_count"] == 0:
            result["errors"].append("PDF has 0 pages")
            return result
    except ImportError:
        logger.debug("PyMuPDF not installed, skipping page count")
    except Exception as e:
        result["errors"].append(f"PyMuPDF error: {e}")
        return result
    
    result["valid"] = True
    return result


def validate_all_downloads(db_url: str, data_dir: str) -> Dict:
    """Validate all downloaded PDFs."""
    stats = {"total": 0, "valid": 0, "invalid": 0, "missing": 0}
    
    with get_session(db_url) as session:
        publications = session.query(Publication).filter(
            Publication.download_status == "downloaded",
            Publication.pdf_path.isnot(None)
        ).all()
        
        stats["total"] = len(publications)
        
        for pub in publications:
            if not pub.pdf_path or not os.path.exists(pub.pdf_path):
                stats["missing"] += 1
                pub.download_status = "failed"
                continue
            
            result = validate_pdf(pub.pdf_path)
            if result["valid"]:
                stats["valid"] += 1
                # Update checksum if missing
                if not pub.sha256_checksum:
                    pub.sha256_checksum = compute_checksum(pub.pdf_path)
            else:
                stats["invalid"] += 1
                logger.warning(f"Invalid PDF {pub.pdf_path}: {result['errors']}")
    
    logger.info(f"Validation: {stats['valid']}/{stats['total']} valid, "
                f"{stats['invalid']} invalid, {stats['missing']} missing")
    return stats
