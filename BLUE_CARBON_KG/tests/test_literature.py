"""Tests for literature collectors, DOI/title normalization, and deduplication."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from config.database import Publication, get_session
from literature.crossref_collector import CrossrefCollector
from literature.deduplication import deduplicate_publications, normalize_doi, normalize_title, title_similarity
from literature.openalex_collector import OpenAlexCollector, reconstruct_abstract
from literature.semantic_collector import SemanticScholarCollector


def test_doi_normalization():
    assert normalize_doi("https://doi.org/10.1038/NGEO123") == "10.1038/ngeo123"
    assert normalize_doi("http://dx.doi.org/10.1016/j.ecss.2020.01/") == "10.1016/j.ecss.2020.01"
    assert normalize_doi("doi:10.1002/abc") == "10.1002/abc"
    assert normalize_doi("") is None
    assert normalize_doi(None) is None


def test_title_normalization_and_similarity():
    t1 = "Soil Organic Carbon Stocks in Mangrove Forests (2024)!"
    t2 = "soil organic carbon stocks in mangrove forests 2024"
    assert normalize_title(t1) == t2
    assert title_similarity(t1, t2) == 1.0
    assert title_similarity(t1, "Seagrass Meadow Nutrient Dynamics") < 0.3


def test_reconstruct_abstract():
    inv = {"Blue": [0], "carbon": [1], "stocks": [2], "in": [3], "mangroves": [4]}
    assert reconstruct_abstract(inv) == "Blue carbon stocks in mangroves"


def test_openalex_response_parsing(tmp_db_url):
    fixture = Path(__file__).parent / "fixtures" / "sample_openalex_response.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    collector = OpenAlexCollector({}, tmp_db_url)
    parsed = collector._parse_work(data["results"][0])
    assert parsed is not None
    assert parsed["doi"] == "10.1234/test.2024.001"
    assert parsed["year"] == 2024
    assert parsed["open_access"] is True
    assert parsed["source_url"] == "https://example.org/paper.pdf"
    assert "mangrove ecosystems." in parsed["abstract"]


def test_crossref_and_semantic_parsing(tmp_db_url):
    cr = CrossrefCollector({}, tmp_db_url)
    cr_item = {
        "DOI": "10.1000/CR.2023.1",
        "title": ["Seagrass Carbon Sequestration Rates"],
        "author": [{"given": "Ada", "family": "Lovelace"}],
        "published-print": {"date-parts": [[2023, 5]]},
        "container-title": ["Marine Chemistry"],
        "abstract": "<jats:p>Organic carbon burial in Zostera marina.</jats:p>",
        "license": [{"URL": "https://creativecommons.org/licenses/by/4.0/"}],
        "is-referenced-by-count": 12,
    }
    parsed_cr = cr._parse_work(cr_item)
    assert parsed_cr["doi"] == "10.1000/cr.2023.1"
    assert parsed_cr["open_access"] is True
    assert parsed_cr["abstract"] == "Organic carbon burial in Zostera marina."

    s2 = SemanticScholarCollector({}, tmp_db_url)
    s2_item = {
        "paperId": "abc123",
        "title": "Salt Marsh Carbon Stocks",
        "authors": [{"name": "Alan Turing"}],
        "year": 2022,
        "journal": {"name": "Estuaries"},
        "externalIds": {"DOI": "10.1000/S2.2022.5"},
        "isOpenAccess": True,
        "openAccessPdf": {"url": "https://repo.example.org/saltmarsh.pdf"},
    }
    parsed_s2 = s2.parse_work(s2_item)
    assert parsed_s2["doi"] == "10.1000/s2.2022.5"
    assert parsed_s2["source_url"] == "https://repo.example.org/saltmarsh.pdf"


def test_deduplication_doi_and_title(tmp_db_url):
    with get_session(tmp_db_url) as session:
        p1 = Publication(doi="10.1000/abc.1", title="Mangrove Blue Carbon Storage Assessment")
        p2 = Publication(doi=None, title="Mangrove Blue Carbon Storage Assessment!")
        p3 = Publication(doi=None, title="Seagrass Meadow Biomass and Carbon Burial")
        session.add_all([p1, p2, p3])
        session.flush()

        stats = deduplicate_publications(session)
        assert stats["title_duplicates"] == 1
        assert stats["duplicates_removed"] == 1

    with get_session(tmp_db_url) as session:
        dups = session.query(Publication).filter_by(is_duplicate=True).all()
        assert len(dups) == 1
        assert dups[0].duplicate_of_id is not None


def test_openalex_dry_run_collection(tmp_db_url):
    fixture = Path(__file__).parent / "fixtures" / "sample_openalex_response.json"
    mock_payload = json.loads(fixture.read_text(encoding="utf-8"))
    collector = OpenAlexCollector({"literature": {"targets": {"mangrove": 5}}}, tmp_db_url)

    with patch.object(collector, "_make_request", return_value=mock_payload):
        count = collector.collect(ecosystem="mangrove", limit=1, dry_run=True)
        assert count >= 1

    # Dry run must not insert rows
    with get_session(tmp_db_url) as session:
        assert session.query(Publication).count() == 0
