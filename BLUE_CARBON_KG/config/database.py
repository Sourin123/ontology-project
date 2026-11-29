"""SQLAlchemy database models for Blue Carbon Knowledge Graph."""
import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional, Generator

from sqlalchemy import (
    create_engine, Column, Integer, String, Text, Float, Boolean,
    DateTime, Enum, ForeignKey, JSON, Index, UniqueConstraint, event
)
from sqlalchemy.orm import (
    DeclarativeBase, Session, sessionmaker, relationship, Mapped, mapped_column
)

logger = logging.getLogger(__name__)


class DownloadStatus:
    """Canonical string constants for publication download statuses."""
    pending = "pending"
    downloaded = "downloaded"
    failed = "failed"
    metadata_only = "metadata_only"


class Base(DeclarativeBase):
    pass


class Publication(Base):
    __tablename__ = "publications"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doi: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True, index=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    authors: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON string
    year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True, index=True)
    journal: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    abstract: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    pdf_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    license_status: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    open_access: Mapped[Optional[bool]] = mapped_column(Boolean, default=False)
    download_status: Mapped[str] = mapped_column(
        String(20), default="pending", index=True
    )  # pending, downloaded, failed, metadata_only
    download_date: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    sha256_checksum: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    source_api: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    search_query: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ecosystem: Mapped[Optional[str]] = mapped_column(String(50), nullable=True, index=True)
    openalex_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    cited_by_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc)
    )
    is_duplicate: Mapped[bool] = mapped_column(Boolean, default=False)
    duplicate_of_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    
    # Relationships
    pdf_document = relationship("PDFDocument", back_populates="publication", uselist=False)
    entities = relationship("ExtractedEntity", back_populates="publication")
    relations = relationship("ExtractedRelation", back_populates="publication")
    measurements = relationship("ExtractedMeasurement", back_populates="publication")
    
    def set_authors(self, authors_list):
        self.authors = json.dumps(authors_list) if authors_list else None
    
    def get_authors(self):
        return json.loads(self.authors) if self.authors else []
    
    def __repr__(self):
        return f"<Publication(id={self.id}, doi='{self.doi}', title='{self.title[:50]}...')>"


class SearchLog(Base):
    __tablename__ = "search_logs"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    api_source: Mapped[str] = mapped_column(String(50), nullable=False)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    ecosystem: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    results_count: Mapped[int] = mapped_column(Integer, default=0)
    page: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    cursor: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


class PDFDocument(Base):
    __tablename__ = "pdf_documents"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    publication_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("publications.id"), nullable=False, index=True
    )
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    file_size: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    page_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    grobid_processed: Mapped[bool] = mapped_column(Boolean, default=False)
    ocr_used: Mapped[bool] = mapped_column(Boolean, default=False)
    text_extracted: Mapped[bool] = mapped_column(Boolean, default=False)
    sections_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    tables_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    references_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    processing_status: Mapped[str] = mapped_column(
        String(20), default="pending"
    )  # pending, processing, completed, failed
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    
    publication = relationship("Publication", back_populates="pdf_document")
    
    def get_sections(self):
        return json.loads(self.sections_json) if self.sections_json else {}
    
    def set_sections(self, sections_dict):
        self.sections_json = json.dumps(sections_dict) if sections_dict else None

    def get_tables(self):
        return json.loads(self.tables_json) if self.tables_json else []

    def set_tables(self, tables_list):
        self.tables_json = json.dumps(tables_list) if tables_list else None

    def get_references(self):
        return json.loads(self.references_json) if self.references_json else []

    def set_references(self, refs_list):
        self.references_json = json.dumps(refs_list) if refs_list else None


class ExtractedEntity(Base):
    __tablename__ = "extracted_entities"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    publication_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("publications.id"), nullable=False, index=True
    )
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    entity_text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ontology_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    start_char: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    end_char: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    section: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    evidence_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_doi: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    extraction_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    extraction_timestamp: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    validation_status: Mapped[str] = mapped_column(String(20), default="pending")
    
    publication = relationship("Publication", back_populates="entities")


class ExtractedRelation(Base):
    __tablename__ = "extracted_relations"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    publication_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("publications.id"), nullable=False, index=True
    )
    subject_entity_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("extracted_entities.id"), nullable=True
    )
    predicate: Mapped[str] = mapped_column(String(100), nullable=False)
    object_entity_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("extracted_entities.id"), nullable=True
    )
    subject_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    object_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    evidence_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    section: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    relation_type: Mapped[str] = mapped_column(
        String(20), default="explicit"
    )  # explicit, inferred, hypothetical
    extraction_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    extraction_timestamp: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    
    publication = relationship("Publication", back_populates="relations")
    subject_entity = relationship("ExtractedEntity", foreign_keys=[subject_entity_id])
    object_entity = relationship("ExtractedEntity", foreign_keys=[object_entity_id])


class ExtractedMeasurement(Base):
    __tablename__ = "extracted_measurements"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    publication_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("publications.id"), nullable=False, index=True
    )
    parameter_type: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    raw_value: Mapped[str] = mapped_column(String(100), nullable=False)
    raw_unit: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    normalized_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    normalized_unit: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    value_min: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    value_max: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    value_mean: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    value_std: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ecosystem: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    species: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    geographic_location: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sampling_depth: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    measurement_method: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    study_period: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    source_page: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    section: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    evidence_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ambiguous: Mapped[bool] = mapped_column(Boolean, default=False)
    validation_status: Mapped[str] = mapped_column(String(20), default="pending")
    extraction_model: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    extraction_timestamp: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )
    
    publication = relationship("Publication", back_populates="measurements")


class RDFTriple(Base):
    __tablename__ = "rdf_triples"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    subject_uri: Mapped[str] = mapped_column(Text, nullable=False)
    predicate_uri: Mapped[str] = mapped_column(Text, nullable=False)
    object_uri_or_literal: Mapped[str] = mapped_column(Text, nullable=False)
    graph_uri: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_publication_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("publications.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=lambda: datetime.now(timezone.utc)
    )


class PipelineCheckpoint(Base):
    __tablename__ = "pipeline_checkpoints"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    stage: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    status: Mapped[str] = mapped_column(
        String(20), default="pending"
    )  # pending, running, completed, failed
    last_processed_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_items: Mapped[int] = mapped_column(Integer, default=0)
    processed_items: Mapped[int] = mapped_column(Integer, default=0)
    error_count: Mapped[int] = mapped_column(Integer, default=0)
    error_details: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)


# ----- Database initialization and session management -----

_engine = None
_SessionFactory = None


def create_database(db_url: str = "sqlite:///data/blue_carbon.db") -> None:
    """Create all database tables."""
    global _engine, _SessionFactory
    
    # Handle relative paths for SQLite
    if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
        db_path = db_url.replace("sqlite:///", "")
        db_dir = os.path.dirname(db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
    
    _engine = create_engine(db_url, echo=False)
    
    # Enable WAL mode for SQLite for better concurrency
    if "sqlite" in db_url:
        @event.listens_for(_engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    
    Base.metadata.create_all(_engine)
    _SessionFactory = sessionmaker(bind=_engine)
    logger.info(f"Database created/connected: {db_url}")


def get_engine(db_url: str = "sqlite:///data/blue_carbon.db"):
    """Get or create the database engine."""
    global _engine, _SessionFactory
    if _engine is None:
        create_database(db_url)
    return _engine


@contextmanager
def get_session(db_url: str = "sqlite:///data/blue_carbon.db") -> Generator[Session, None, None]:
    """Context manager for database sessions."""
    global _SessionFactory
    if _SessionFactory is None:
        create_database(db_url)
    
    session = _SessionFactory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_or_create_checkpoint(session: Session, stage: str) -> PipelineCheckpoint:
    """Get or create a pipeline checkpoint for a stage."""
    checkpoint = session.query(PipelineCheckpoint).filter_by(stage=stage).first()
    if checkpoint is None:
        checkpoint = PipelineCheckpoint(stage=stage, status="pending")
        session.add(checkpoint)
        session.flush()
    return checkpoint
