"""Shared pytest fixtures for Blue Carbon Knowledge Graph tests."""
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.database import (
    ExtractedEntity,
    ExtractedMeasurement,
    ExtractedRelation,
    Publication,
    create_database,
    get_session,
)


@pytest.fixture
def tmp_db_url(tmp_path):
    """Create a fresh isolated SQLite database for each test."""
    db_file = tmp_path / "test_blue_carbon.db"
    url = f"sqlite:///{db_file}"
    # Reset module-level engine cache between tests
    import config.database as db_mod
    db_mod._engine = None
    db_mod._SessionFactory = None
    create_database(url)
    yield url
    if db_mod._engine is not None:
        db_mod._engine.dispose()
    db_mod._engine = None
    db_mod._SessionFactory = None


@pytest.fixture
def sample_text():
    fixture_path = Path(__file__).parent / "fixtures" / "sample_text.txt"
    return fixture_path.read_text(encoding="utf-8")


@pytest.fixture
def sample_pdf(tmp_path, sample_text):
    """Generate a valid synthetic scientific PDF with sections and a table via PyMuPDF."""
    import fitz

    pdf_path = tmp_path / "synthetic_paper.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 60), "Mangrove Blue Carbon Assessment\n\n" + sample_text, fontsize=10)

    # Second page with a drawn grid table for TableExtractor verification
    page2 = doc.new_page(width=595, height=842)
    page2.insert_text((50, 50), "Table 1. Soil organic carbon measurements across depths.", fontsize=10)
    x_cols = [50, 200, 350, 500]
    y_rows = [80, 110, 140, 170]
    for y in y_rows:
        page2.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        page2.draw_line((x, y_rows[0]), (x, y_rows[-1]))

    grid_data = [
        ["Ecosystem", "Depth", "SOC Stock"],
        ["Mangrove", "0-30 cm", "92.5 Mg C ha-1"],
        ["Seagrass", "0-30 cm", "61.0 Mg C ha-1"],
    ]
    for r_idx, row in enumerate(grid_data):
        for c_idx, val in enumerate(row):
            page2.insert_text((x_cols[c_idx] + 6, y_rows[r_idx] + 20), val, fontsize=9)

    doc.save(str(pdf_path))
    doc.close()
    return str(pdf_path)


@pytest.fixture
def populated_db(tmp_db_url):
    """Populate temporary DB with a synthetic paper, entities, relations, and measurements."""
    with get_session(tmp_db_url) as session:
        pub = Publication(
            doi="10.1234/synthetic.2024.001",
            title="Synthetic Mangrove Blue Carbon Study",
            year=2024,
            journal="Coastal Carbon Journal",
            abstract="Synthetic abstract on mangrove soil organic carbon.",
            open_access=True,
            ecosystem="mangrove",
            download_status="downloaded",
        )
        pub.set_authors(["Jane Doe", "John Smith"])
        session.add(pub)
        session.flush()

        session.add(
            ExtractedEntity(
                publication_id=pub.id,
                entity_type="Ecosystem",
                entity_text="mangrove forests",
                normalized_text="Mangrove",
                section="results",
                page_number=1,
                evidence_text="In this study, we investigated soil organic carbon stocks in mangrove forests.",
                source_doi=pub.doi,
                confidence=0.95,
                extraction_model="rule_lexicon",
                validation_status="valid",
            )
        )
        session.add(
            ExtractedEntity(
                publication_id=pub.id,
                entity_type="CarbonPool",
                entity_text="soil organic carbon",
                normalized_text="SoilOrganicCarbon",
                section="results",
                page_number=1,
                evidence_text="The mean soil organic carbon stock was 185.3 ± 42.7 Mg C ha⁻¹.",
                source_doi=pub.doi,
                confidence=0.95,
                extraction_model="rule_lexicon",
                validation_status="valid",
            )
        )
        session.add(
            ExtractedRelation(
                publication_id=pub.id,
                predicate="hasCarbonPool",
                subject_text="mangrove forests",
                object_text="soil organic carbon",
                evidence_text="In this study, we investigated soil organic carbon stocks in mangrove forests.",
                section="abstract",
                page_number=1,
                confidence=0.85,
                relation_type="experimental_finding",
                extraction_model="pattern_based",
            )
        )
        session.add(
            ExtractedRelation(
                publication_id=pub.id,
                predicate="performsProcess",
                subject_text="mangrove forests",
                object_text="carbon burial",
                evidence_text="We hypothesize that tidal hydrology may increase carbon burial rates.",
                section="discussion",
                page_number=1,
                confidence=0.70,
                relation_type="hypothesis",
                extraction_model="pattern_based",
            )
        )
        session.add(
            ExtractedMeasurement(
                publication_id=pub.id,
                parameter_type="soil_organic_carbon_stock",
                raw_value="185.3 ± 42.7",
                raw_unit="Mg C ha⁻¹",
                normalized_value=185.3,
                normalized_unit="Mg C ha-1",
                value_mean=185.3,
                value_std=42.7,
                ecosystem="mangrove",
                sampling_depth="top 1 m",
                measurement_method="sediment core",
                source_page=1,
                section="results",
                evidence_text="The mean soil organic carbon stock was 185.3 ± 42.7 Mg C ha⁻¹ in the top 1 m of soil.",
                confidence=0.9,
                ambiguous=False,
                validation_status="valid",
                extraction_model="regex+pint",
            )
        )
        session.add(
            ExtractedMeasurement(
                publication_id=pub.id,
                parameter_type="carbon_burial_rate",
                raw_value="150",
                raw_unit="g C m⁻² yr⁻¹",
                normalized_value=1.5,
                normalized_unit="Mg C ha-1 yr-1",
                ecosystem="mangrove",
                species="Rhizophora apiculata",
                source_page=1,
                section="results",
                evidence_text="Carbon burial rates averaged 150 g C m⁻² yr⁻¹ in Rhizophora apiculata stands.",
                confidence=0.9,
                ambiguous=False,
                validation_status="valid",
                extraction_model="regex+pint",
            )
        )
    return tmp_db_url
