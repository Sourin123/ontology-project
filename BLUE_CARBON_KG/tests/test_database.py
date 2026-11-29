"""Tests for SQLAlchemy database schema, checkpoints, and session lifecycle."""
import pytest
from sqlalchemy.exc import IntegrityError

from config.database import (
    DownloadStatus,
    PipelineCheckpoint,
    Publication,
    SearchLog,
    get_or_create_checkpoint,
    get_session,
)


def test_create_database_and_add_publication(tmp_db_url):
    with get_session(tmp_db_url) as session:
        pub = Publication(
            doi="10.1000/test.001",
            title="Mangrove Soil Organic Carbon Assessment",
            year=2024,
            journal="Marine Ecology",
            open_access=True,
            ecosystem="mangrove",
            download_status=DownloadStatus.pending,
        )
        pub.set_authors(["Alice", "Bob"])
        session.add(pub)

    with get_session(tmp_db_url) as session:
        fetched = session.query(Publication).filter_by(doi="10.1000/test.001").first()
        assert fetched is not None
        assert fetched.title == "Mangrove Soil Organic Carbon Assessment"
        assert fetched.get_authors() == ["Alice", "Bob"]


def test_duplicate_doi_constraint(tmp_db_url):
    with get_session(tmp_db_url) as session:
        session.add(Publication(doi="10.1000/dup.001", title="First Paper"))

    with pytest.raises(IntegrityError):
        with get_session(tmp_db_url) as session:
            session.add(Publication(doi="10.1000/dup.001", title="Second Paper"))


def test_search_log_and_checkpoint(tmp_db_url):
    with get_session(tmp_db_url) as session:
        session.add(
            SearchLog(
                api_source="openalex",
                query_text="mangrove blue carbon",
                ecosystem="mangrove",
                results_count=42,
                page=1,
            )
        )
        cp = get_or_create_checkpoint(session, "literature")
        cp.status = "completed"
        cp.processed_items = 42

    with get_session(tmp_db_url) as session:
        logs = session.query(SearchLog).all()
        assert len(logs) == 1
        assert logs[0].results_count == 42
        cp = session.query(PipelineCheckpoint).filter_by(stage="literature").first()
        assert cp is not None
        assert cp.status == "completed"
        assert cp.processed_items == 42


def test_session_rollback_on_error(tmp_db_url):
    try:
        with get_session(tmp_db_url) as session:
            session.add(Publication(doi="10.1000/rb.001", title="Should Rollback"))
            raise RuntimeError("Simulated failure")
    except RuntimeError:
        pass

    with get_session(tmp_db_url) as session:
        assert session.query(Publication).filter_by(doi="10.1000/rb.001").first() is None
