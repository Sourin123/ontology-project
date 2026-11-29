"""Tests for PyMuPDF text extraction, section parsing, tables, GROBID, and OCR."""
from pdf_processing.grobid_parser import GROBIDParser
from pdf_processing.ocr_processor import OCRProcessor
from pdf_processing.table_extractor import TableExtractor
from pdf_processing.text_extractor import TextExtractor


SAMPLE_TEI = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <profileDesc>
      <abstract><p>Synthetic TEI abstract about mangrove carbon stocks.</p></abstract>
    </profileDesc>
  </teiHeader>
  <text>
    <body>
      <div><head>Introduction</head><p>Mangroves store large amounts of organic carbon.</p></div>
      <div><head>Methods</head><p>Sediment cores were collected to 1 m depth.</p></div>
    </body>
    <back>
      <listBibl>
        <biblStruct>
          <analytic><title level="a">Blue Carbon Primer</title><idno type="DOI">10.1000/ref1</idno></analytic>
          <monogr><imprint><date when="2020"/></imprint></monogr>
        </biblStruct>
      </listBibl>
    </back>
  </text>
</TEI>"""


def test_text_and_section_extraction(sample_pdf):
    extractor = TextExtractor()
    data = extractor.extract(sample_pdf)
    assert data["page_count"] == 2
    assert "soil organic carbon" in data["full_text"].lower()
    assert len(data["pages"][0]["blocks"]) > 0

    sections = extractor.extract_by_section(sample_pdf, extracted=data)
    assert "abstract" in sections
    assert "methods" in sections
    assert "results" in sections
    assert "discussion" in sections
    assert "_page_spans" in sections


def test_table_extraction(sample_pdf):
    tbl_ext = TableExtractor()
    tables = tbl_ext.extract_tables(sample_pdf)
    assert len(tables) >= 1
    assert tables[0]["page"] == 2
    assert tables[0]["is_measurement_table"] is True
    parsed_rows = tbl_ext.parse_measurement_table(tables[0])
    assert len(parsed_rows) >= 1


def test_grobid_tei_parsing_and_unavailable_fallback():
    parser = GROBIDParser("http://127.0.0.1:59999")
    assert parser.is_available() is False

    sections = parser.extract_sections(SAMPLE_TEI)
    assert "abstract" in sections
    assert "introduction" in sections
    assert "methods" in sections

    refs = parser.extract_references(SAMPLE_TEI)
    assert len(refs) == 1
    assert refs[0]["doi"] == "10.1000/ref1"


def test_ocr_detection(sample_pdf, tmp_path):
    import fitz

    ocr = OCRProcessor()
    assert ocr.needs_ocr(sample_pdf) is False

    blank_pdf = tmp_path / "scanned_empty.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(str(blank_pdf))
    doc.close()
    assert ocr.needs_ocr(str(blank_pdf)) is True
