"""PyMuPDF-based scientific PDF text and section extraction."""
import logging
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SECTION_PATTERNS = [
    ("abstract", re.compile(r"^\s*(?:\d+[\.\s]*)?abstract\b", re.IGNORECASE)),
    ("introduction", re.compile(r"^\s*(?:\d+[\.\s]*)?introduction\b", re.IGNORECASE)),
    ("methods", re.compile(
        r"^\s*(?:\d+[\.\s]*)?(?:materials?\s+and\s+methods?|methods?|methodology|study\s+area(?:\s+and\s+methods?)?|experimental)\b",
        re.IGNORECASE,
    )),
    ("results", re.compile(r"^\s*(?:\d+[\.\s]*)?results?(?:\s+and\s+discussion)?\b", re.IGNORECASE)),
    ("discussion", re.compile(r"^\s*(?:\d+[\.\s]*)?discussion\b", re.IGNORECASE)),
    ("conclusion", re.compile(r"^\s*(?:\d+[\.\s]*)?conclusions?\b", re.IGNORECASE)),
    ("references", re.compile(r"^\s*(?:\d+[\.\s]*)?(?:references|bibliography|literature\s+cited)\b", re.IGNORECASE)),
]


class TextExtractor:
    """Extract text, page coordinates, metadata, and sections from PDFs via PyMuPDF."""

    def __init__(self, max_pages: int = 200) -> None:
        self.max_pages = max_pages

    def extract(self, pdf_path: str) -> Dict[str, Any]:
        """Extract full text, per-page text, coordinates, and document metadata."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        import fitz  # PyMuPDF

        file_size = os.path.getsize(pdf_path)
        pages: List[Dict[str, Any]] = []
        all_text_parts: List[str] = []

        with fitz.open(pdf_path) as doc:
            page_count = len(doc)
            metadata = dict(doc.metadata or {})

            for idx in range(min(page_count, self.max_pages)):
                page = doc[idx]
                page_num = idx + 1
                page_text = page.get_text("text") or ""
                blocks = []
                for b in page.get_text("blocks") or []:
                    # (x0, y0, x1, y1, text, block_no, block_type)
                    if len(b) >= 5 and isinstance(b[4], str) and b[4].strip():
                        blocks.append({
                            "bbox": [round(float(v), 2) for v in b[:4]],
                            "text": b[4].strip(),
                            "block_no": int(b[5]) if len(b) > 5 else 0,
                        })

                pages.append({
                    "page": page_num,
                    "text": page_text,
                    "char_count": len(page_text.strip()),
                    "blocks": blocks,
                })
                if page_text.strip():
                    all_text_parts.append(page_text)

        return {
            "file_path": pdf_path,
            "file_size": file_size,
            "page_count": page_count,
            "metadata": metadata,
            "full_text": "\n\n".join(all_text_parts),
            "pages": pages,
        }

    def extract_by_section(
        self, pdf_path: str, extracted: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Segment PDF text into standard scientific sections while preserving page mapping.

        Returns a dict containing section texts plus ``_page_spans`` mapping each section
        to the page numbers it spans.
        """
        data = extracted or self.extract(pdf_path)
        pages = data.get("pages", [])

        sections: Dict[str, List[str]] = {}
        section_pages: Dict[str, List[int]] = {}
        current_section = "front_matter"

        for page_info in pages:
            page_num = page_info["page"]
            lines = page_info.get("text", "").splitlines()
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                detected = self._detect_heading(stripped)
                if detected:
                    current_section = detected
                sections.setdefault(current_section, []).append(line)
                pages_list = section_pages.setdefault(current_section, [])
                if page_num not in pages_list:
                    pages_list.append(page_num)

        result: Dict[str, Any] = {
            sec: "\n".join(lines).strip()
            for sec, lines in sections.items()
            if lines
        }

        # Guarantee at least full_text fallback if heuristics captured only front_matter
        if list(result.keys()) == ["front_matter"] and data.get("full_text"):
            result["body"] = result.pop("front_matter")
            if "front_matter" in section_pages:
                section_pages["body"] = section_pages.pop("front_matter")

        result["_page_spans"] = section_pages
        return result

    def extract_tables_text(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Extract basic table blocks / captions via PyMuPDF."""
        from pdf_processing.table_extractor import TableExtractor

        return TableExtractor().extract_tables(pdf_path)

    @staticmethod
    def _detect_heading(line: str) -> Optional[str]:
        """Return canonical section name if *line* looks like a section header."""
        if len(line) > 80:
            return None
        for name, pattern in SECTION_PATTERNS:
            if pattern.match(line):
                return name
        return None
