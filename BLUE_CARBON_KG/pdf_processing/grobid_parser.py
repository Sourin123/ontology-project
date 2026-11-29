"""GROBID TEI/XML scientific PDF parser with graceful fallback."""
import logging
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}


class GROBIDParser:
    """Client for a local GROBID REST service (/api/processFulltextDocument)."""

    def __init__(self, base_url: str = "http://localhost:8070", timeout: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def is_available(self) -> bool:
        """Check whether the GROBID server is reachable."""
        try:
            resp = requests.get(f"{self.base_url}/api/isalive", timeout=3)
            return resp.status_code == 200
        except requests.exceptions.RequestException:
            return False

    def parse(self, pdf_path: str, consolidate_citations: int = 0) -> Optional[str]:
        """Submit a PDF to GROBID and return raw TEI/XML string."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        url = f"{self.base_url}/api/processFulltextDocument"
        with open(pdf_path, "rb") as f:
            files = {"input": (os.path.basename(pdf_path), f, "application/pdf")}
            data = {
                "consolidateHeader": "0",
                "consolidateCitations": str(consolidate_citations),
                "teiCoordinates": "p,s,biblStruct",
            }
            resp = requests.post(url, files=files, data=data, timeout=self.timeout)
            resp.raise_for_status()
            return resp.text

    def extract_sections(self, tei_xml: Optional[str]) -> Dict[str, str]:
        """Parse TEI/XML into normalized section name -> text mapping."""
        if not tei_xml:
            return {}

        root = ET.fromstring(tei_xml)
        sections: Dict[str, str] = {}

        # Abstract
        abstract_el = root.find(".//tei:profileDesc/tei:abstract", TEI_NS)
        if abstract_el is not None:
            abs_text = self._elem_text(abstract_el)
            if abs_text:
                sections["abstract"] = abs_text

        # Body divs
        for div in root.findall(".//tei:text/tei:body/tei:div", TEI_NS):
            head_el = div.find("tei:head", TEI_NS)
            heading = (head_el.text or "").strip() if head_el is not None else "body"
            canonical = self._normalize_heading(heading)
            paragraphs = [self._elem_text(p) for p in div.findall(".//tei:p", TEI_NS)]
            body_text = "\n".join(p for p in paragraphs if p)
            if body_text:
                if canonical in sections:
                    sections[canonical] += "\n" + body_text
                else:
                    sections[canonical] = body_text

        return sections

    def extract_references(self, tei_xml: Optional[str]) -> List[Dict[str, Any]]:
        """Extract bibliographic references from TEI/XML."""
        if not tei_xml:
            return []

        root = ET.fromstring(tei_xml)
        refs: List[Dict[str, Any]] = []
        for bibl in root.findall(".//tei:listBibl/tei:biblStruct", TEI_NS):
            title_el = bibl.find(".//tei:title[@level='a']", TEI_NS)
            if title_el is None:
                title_el = bibl.find(".//tei:title", TEI_NS)
            title = self._elem_text(title_el) if title_el is not None else ""
            doi_el = bibl.find(".//tei:idno[@type='DOI']", TEI_NS)
            doi = (doi_el.text or "").strip() if doi_el is not None else None
            date_el = bibl.find(".//tei:date[@when]", TEI_NS)
            year = date_el.attrib.get("when", "")[:4] if date_el is not None else None
            refs.append({"title": title, "doi": doi, "year": year})
        return refs

    def extract_tables(self, tei_xml: Optional[str]) -> List[Dict[str, Any]]:
        """Extract tables and captions from TEI/XML."""
        if not tei_xml:
            return []

        root = ET.fromstring(tei_xml)
        tables: List[Dict[str, Any]] = []
        for idx, fig in enumerate(root.findall(".//tei:figure[@type='table']", TEI_NS), 1):
            head_el = fig.find("tei:head", TEI_NS)
            desc_el = fig.find("tei:figDesc", TEI_NS)
            table_el = fig.find("tei:table", TEI_NS)
            rows: List[List[str]] = []
            if table_el is not None:
                for row in table_el.findall("tei:row", TEI_NS):
                    cells = [self._elem_text(c) for c in row.findall("tei:cell", TEI_NS)]
                    if any(cells):
                        rows.append(cells)
            tables.append({
                "table_index": idx,
                "caption": " ".join(
                    p for p in [
                        self._elem_text(head_el) if head_el is not None else "",
                        self._elem_text(desc_el) if desc_el is not None else "",
                    ] if p
                ),
                "rows": rows,
                "source": "grobid",
            })
        return tables

    @staticmethod
    def _elem_text(el: Optional[ET.Element]) -> str:
        if el is None:
            return ""
        return " ".join("".join(el.itertext()).split())

    @staticmethod
    def _normalize_heading(heading: str) -> str:
        h = heading.lower().strip()
        if "intro" in h:
            return "introduction"
        if "method" in h or "material" in h or "study area" in h:
            return "methods"
        if "result" in h and "discuss" in h:
            return "results_and_discussion"
        if "result" in h:
            return "results"
        if "discuss" in h:
            return "discussion"
        if "conclu" in h:
            return "conclusion"
        if "abstract" in h:
            return "abstract"
        return heading.lower().replace(" ", "_") or "body"
