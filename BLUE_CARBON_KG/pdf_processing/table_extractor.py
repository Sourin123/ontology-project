"""Scientific table extraction using PyMuPDF (with optional Camelot fallback)."""
import logging
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

TABLE_CAPTION_RE = re.compile(r"^\s*table\s+\d+[:.\s].*", re.IGNORECASE)
MEASUREMENT_HEADER_HINTS = (
    "soc", "carbon", "stock", "sequestration", "burial", "biomass",
    "depth", "salinity", "ph", "temperature", "density", "mg c", "g c",
    "species", "site", "location", "ecosystem",
)


class TableExtractor:
    """Extract tables and captions from scientific PDFs."""

    def __init__(self, use_camelot: bool = False) -> None:
        self.use_camelot = use_camelot

    def extract_tables(self, pdf_path: str, max_pages: int = 200) -> List[Dict[str, Any]]:
        """Extract tables from a PDF using PyMuPDF and optionally Camelot."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        tables = self._extract_with_pymupdf(pdf_path, max_pages=max_pages)

        if not tables and self.use_camelot:
            tables = self._extract_with_camelot(pdf_path)

        return tables

    def _extract_with_pymupdf(self, pdf_path: str, max_pages: int = 200) -> List[Dict[str, Any]]:
        import fitz

        extracted: List[Dict[str, Any]] = []
        with fitz.open(pdf_path) as doc:
            for idx in range(min(len(doc), max_pages)):
                page = doc[idx]
                page_num = idx + 1
                captions = self._find_page_table_captions(page.get_text("text") or "")

                if not hasattr(page, "find_tables"):
                    continue

                try:
                    finder = page.find_tables()
                    page_tables = getattr(finder, "tables", []) or []
                except Exception as exc:
                    logger.debug("PyMuPDF find_tables failed on page %d: %s", page_num, exc)
                    continue

                for t_idx, tbl in enumerate(page_tables):
                    raw_rows = tbl.extract() or []
                    cleaned_rows = [
                        [str(cell or "").strip() for cell in row]
                        for row in raw_rows
                        if any(str(cell or "").strip() for cell in row)
                    ]
                    if len(cleaned_rows) < 2:
                        continue

                    headers = cleaned_rows[0]
                    rows = cleaned_rows[1:]
                    caption = captions[t_idx] if t_idx < len(captions) else (captions[0] if captions else "")
                    extracted.append({
                        "page": page_num,
                        "table_index": len(extracted) + 1,
                        "caption": caption,
                        "headers": headers,
                        "rows": rows,
                        "is_measurement_table": self.is_measurement_table(headers, caption),
                        "source": "pymupdf",
                    })

        return extracted

    def _extract_with_camelot(self, pdf_path: str) -> List[Dict[str, Any]]:
        try:
            import camelot
        except ImportError:
            logger.debug("Camelot not installed; skipping Camelot table extraction.")
            return []

        extracted: List[Dict[str, Any]] = []
        try:
            tables = camelot.read_pdf(pdf_path, pages="all", flavor="stream")
            for idx, tbl in enumerate(tables, 1):
                df = tbl.df
                if df.empty or len(df) < 2:
                    continue
                headers = [str(v).strip() for v in df.iloc[0].tolist()]
                rows = [[str(v).strip() for v in row] for row in df.iloc[1:].values.tolist()]
                extracted.append({
                    "page": int(getattr(tbl, "page", 0) or 0),
                    "table_index": idx,
                    "caption": "",
                    "headers": headers,
                    "rows": rows,
                    "is_measurement_table": self.is_measurement_table(headers, ""),
                    "source": "camelot",
                })
        except Exception as exc:
            logger.warning("Camelot failed on %s: %s", pdf_path, exc)
        return extracted

    def parse_measurement_table(self, table_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert a measurement table into row-wise structured records."""
        headers = table_data.get("headers", [])
        rows = table_data.get("rows", [])
        records: List[Dict[str, Any]] = []

        for row in rows:
            record = {}
            for col_idx, val in enumerate(row):
                key = headers[col_idx] if col_idx < len(headers) and headers[col_idx] else f"col_{col_idx}"
                record[key] = val
            if any(v for v in record.values()):
                records.append(record)
        return records

    @staticmethod
    def is_measurement_table(headers: List[str], caption: str = "") -> bool:
        combined = (" ".join(headers) + " " + caption).lower()
        return any(hint in combined for hint in MEASUREMENT_HEADER_HINTS)

    @staticmethod
    def _find_page_table_captions(page_text: str) -> List[str]:
        return [
            line.strip()
            for line in page_text.splitlines()
            if TABLE_CAPTION_RE.match(line.strip())
        ]
