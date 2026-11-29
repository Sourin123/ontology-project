"""Tesseract OCR fallback processor for scanned scientific PDFs."""
import logging
import os
import shutil
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class OCRProcessor:
    """Detect scanned PDFs and apply Tesseract OCR via PyMuPDF page rendering."""

    def __init__(self, language: str = "eng", min_chars_per_page: int = 80, dpi: int = 250) -> None:
        self.language = language
        self.min_chars_per_page = min_chars_per_page
        self.dpi = dpi

    @staticmethod
    def is_available() -> bool:
        """Return True if both pytesseract and the tesseract binary are available."""
        try:
            import pytesseract  # noqa: F401
        except ImportError:
            return False
        return shutil.which("tesseract") is not None

    def needs_ocr(self, pdf_path: str, sample_pages: int = 3) -> bool:
        """Return True when ordinary text extraction yields sparse text."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        import fitz

        with fitz.open(pdf_path) as doc:
            if len(doc) == 0:
                return False
            checked = min(len(doc), sample_pages)
            total_chars = sum(len((doc[i].get_text("text") or "").strip()) for i in range(checked))
            avg_chars = total_chars / checked
            return avg_chars < self.min_chars_per_page

    def ocr_pdf(self, pdf_path: str, max_pages: int = 100) -> Dict[str, Any]:
        """Run OCR on each page of a PDF rendered via PyMuPDF."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if not self.is_available():
            logger.warning("Tesseract binary or pytesseract unavailable; skipping OCR for %s", pdf_path)
            return {"full_text": "", "pages": [], "ocr_applied": False, "error": "tesseract_unavailable"}

        import fitz
        import pytesseract
        from PIL import Image
        import io

        pages: List[Dict[str, Any]] = []
        full_parts: List[str] = []

        with fitz.open(pdf_path) as doc:
            for idx in range(min(len(doc), max_pages)):
                page = doc[idx]
                pix = page.get_pixmap(dpi=self.dpi)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text = pytesseract.image_to_string(img, lang=self.language) or ""
                pages.append({
                    "page": idx + 1,
                    "text": text,
                    "char_count": len(text.strip()),
                    "blocks": [],
                })
                if text.strip():
                    full_parts.append(text)

        return {
            "file_path": pdf_path,
            "page_count": len(pages),
            "full_text": "\n\n".join(full_parts),
            "pages": pages,
            "ocr_applied": True,
        }
