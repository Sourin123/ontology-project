#!/usr/bin/env python3
"""
Blue Carbon Knowledge Graph - Main CLI Entry Point.

Automated Blue Carbon Literature Extraction and Knowledge Graph Construction.
"""
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import click
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.database import (
    DownloadStatus,
    ExtractedEntity,
    ExtractedMeasurement,
    ExtractedRelation,
    PDFDocument,
    Publication,
    create_database,
    get_or_create_checkpoint,
    get_session,
)

load_dotenv()
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

logger = logging.getLogger("blue_carbon")


def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """Configure console and file logging."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration YAML and apply environment overrides."""
    if config_path is None:
        config_path = os.path.join(PROJECT_ROOT, "config", "settings.yaml")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config.setdefault("hardware", {})
    config["hardware"]["device"] = os.getenv("DEVICE", config["hardware"].get("device", "auto"))
    return config


def get_db_url(config: Dict[str, Any]) -> str:
    """Resolve SQLite database URL relative to project root."""
    db_url = config.get("database", {}).get("url", "sqlite:///data/blue_carbon.db")
    if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:////"):
        rel_path = db_url.replace("sqlite:///", "")
        abs_path = os.path.join(PROJECT_ROOT, rel_path)
        db_url = f"sqlite:///{abs_path}"
    return db_url


def print_summary(stage: str, stats: Dict[str, Any]) -> None:
    """Print structured execution summary."""
    click.echo("\n" + "=" * 60)
    click.echo(f"  STAGE: {stage.upper()} - SUMMARY")
    click.echo("=" * 60)
    for key, value in stats.items():
        click.echo(f"  {key}: {value}")
    click.echo("=" * 60 + "\n")


# ===== STAGE IMPLEMENTATIONS =====

def run_literature(
    config: Dict[str, Any],
    db_url: str,
    ecosystem: str,
    limit: Optional[int],
    resume: bool,
    dry_run: bool,
) -> Dict[str, Any]:
    """Stage 1: Literature discovery across OpenAlex, Crossref, and Semantic Scholar."""
    from literature.crossref_collector import CrossrefCollector
    from literature.deduplication import deduplicate_publications
    from literature.openalex_collector import OpenAlexCollector
    from literature.semantic_collector import SemanticScholarCollector

    stats: Dict[str, Any] = {
        "discovered": 0,
        "unique_publications": 0,
        "duplicates_removed": 0,
        "errors": 0,
    }

    with get_session(db_url) as session:
        cp = get_or_create_checkpoint(session, "literature")
        cp.status = "running"
        cp.started_at = datetime.now(timezone.utc)

    ecosystems = (
        [ecosystem]
        if ecosystem != "all"
        else ["mangrove", "seagrass", "salt_marsh", "cross_ecosystem"]
    )
    per_eco_limit = max(1, limit // len(ecosystems)) if limit else None

    for eco in ecosystems:
        logger.info("Collecting literature for ecosystem: %s", eco)
        oa_lim = max(1, int(per_eco_limit * 0.6)) if per_eco_limit else None
        cr_lim = max(1, int(per_eco_limit * 0.25)) if per_eco_limit else None
        s2_lim = max(1, int(per_eco_limit * 0.15)) if per_eco_limit else None

        for name, collector, col_lim in [
            ("OpenAlex", OpenAlexCollector(config, db_url), oa_lim),
            ("Crossref", CrossrefCollector(config, db_url), cr_lim),
            ("SemanticScholar", SemanticScholarCollector(config, db_url), s2_lim),
        ]:
            try:
                count = collector.collect(
                    ecosystem=eco,
                    limit=col_lim,
                    dry_run=dry_run,
                    resume=resume,
                )
                stats["discovered"] += count
                logger.info("%s: +%d records for %s", name, count, eco)
            except Exception as exc:
                logger.error("%s error for %s: %s", name, eco, exc)
                stats["errors"] += 1

    if not dry_run:
        with get_session(db_url) as session:
            dedup_stats = deduplicate_publications(session)
            stats["duplicates_removed"] = dedup_stats.get("duplicates_removed", 0)
            unique_count = session.query(Publication).filter_by(is_duplicate=False).count()
            stats["unique_publications"] = unique_count

            cp = get_or_create_checkpoint(session, "literature")
            cp.status = "completed"
            cp.processed_items = unique_count
            cp.error_count = stats["errors"]
            cp.completed_at = datetime.now(timezone.utc)

    print_summary("literature", stats)
    return stats


def run_download(
    config: Dict[str, Any],
    db_url: str,
    limit: Optional[int],
    resume: bool,
    dry_run: bool,
) -> Dict[str, Any]:
    """Stage 2: Legal open-access PDF retrieval and validation."""
    from downloader.pdf_downloader import PDFDownloader

    with get_session(db_url) as session:
        cp = get_or_create_checkpoint(session, "download")
        cp.status = "running"
        cp.started_at = datetime.now(timezone.utc)

    output_dir = os.path.join(PROJECT_ROOT, "data", "raw_papers")
    downloader = PDFDownloader(config, db_url)
    stats = downloader.download_batch(
        output_dir=output_dir,
        limit=limit,
        resume=resume,
        dry_run=dry_run,
    )

    if not dry_run:
        with get_session(db_url) as session:
            cp = get_or_create_checkpoint(session, "download")
            cp.status = "completed"
            cp.processed_items = stats.get("downloaded", 0) + stats.get("skipped", 0)
            cp.error_count = stats.get("failed", 0)
            cp.completed_at = datetime.now(timezone.utc)

    print_summary("download", stats)
    return stats


def run_pdf_processing(
    config: Dict[str, Any],
    db_url: str,
    limit: Optional[int],
    resume: bool,
) -> Dict[str, Any]:
    """Stage 3: PDF parsing (PyMuPDF, optional GROBID, TableExtractor, OCR fallback)."""
    from pdf_processing.grobid_parser import GROBIDParser
    from pdf_processing.ocr_processor import OCRProcessor
    from pdf_processing.table_extractor import TableExtractor
    from pdf_processing.text_extractor import TextExtractor

    stats = {"processed": 0, "failed": 0, "grobid_used": 0, "ocr_used": 0, "tables_extracted": 0}
    processed_dir = os.path.join(PROJECT_ROOT, "data", "processed")
    os.makedirs(processed_dir, exist_ok=True)

    with get_session(db_url) as session:
        cp = get_or_create_checkpoint(session, "pdf_processing")
        cp.status = "running"
        cp.started_at = datetime.now(timezone.utc)

    pdf_cfg = config.get("pdf_processing", {})
    text_extractor = TextExtractor(max_pages=pdf_cfg.get("max_pages", 200))
    table_extractor = TableExtractor(use_camelot=False)
    ocr_processor = OCRProcessor(language=pdf_cfg.get("ocr_language", "eng"))
    grobid_url = pdf_cfg.get("grobid_url", "http://localhost:8070")
    grobid = GROBIDParser(grobid_url)
    grobid_requested = bool(pdf_cfg.get("use_grobid", False))
    use_grobid = bool(grobid_requested and grobid.is_available())
    if grobid_requested and not use_grobid:
        logger.warning(
            "GROBID is enabled in config but unreachable at %s (Docker/GROBID not running). "
            "Falling back cleanly to PyMuPDF.",
            grobid_url,
        )
    use_ocr = bool(pdf_cfg.get("use_ocr", True))

    pub_rows: List[Dict[str, Any]] = []
    with get_session(db_url) as session:
        query = session.query(Publication).filter(
            Publication.download_status == DownloadStatus.downloaded,
            Publication.pdf_path.isnot(None),
        )
        if resume:
            done_ids = [
                d.publication_id
                for d in session.query(PDFDocument).filter(
                    PDFDocument.processing_status == "completed"
                ).all()
            ]
            if done_ids:
                query = query.filter(Publication.id.notin_(done_ids))
        pubs = query.limit(limit).all() if limit else query.all()
        for pub in pubs:
            pub_rows.append({"id": pub.id, "doi": pub.doi, "title": pub.title, "pdf_path": pub.pdf_path})

    for pub in pub_rows:
        pdf_path = pub["pdf_path"]
        try:
            if not pdf_path or not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF missing: {pdf_path}")

            extracted = text_extractor.extract(pdf_path)
            ocr_applied = False

            if use_ocr and ocr_processor.needs_ocr(pdf_path):
                ocr_res = ocr_processor.ocr_pdf(pdf_path)
                if ocr_res.get("ocr_applied") and ocr_res.get("full_text"):
                    extracted["full_text"] = ocr_res["full_text"]
                    extracted["pages"] = ocr_res["pages"]
                    ocr_applied = True
                    stats["ocr_used"] += 1

            sections = text_extractor.extract_by_section(pdf_path, extracted=extracted)
            tables = table_extractor.extract_tables(pdf_path)
            references: List[Dict[str, Any]] = []
            grobid_applied = False

            if use_grobid:
                try:
                    tei = grobid.parse(pdf_path)
                    grobid_sections = grobid.extract_sections(tei)
                    if grobid_sections:
                        sections.update(grobid_sections)
                        grobid_applied = True
                        stats["grobid_used"] += 1
                    references = grobid.extract_references(tei)
                    grobid_tables = grobid.extract_tables(tei)
                    if grobid_tables:
                        tables.extend(grobid_tables)
                except Exception as exc:
                    logger.warning("GROBID failed on %s: %s", pdf_path, exc)

            stats["tables_extracted"] += len(tables)

            # Save processed JSON snapshot
            out_json = os.path.join(processed_dir, f"pub_{pub['id']}.json")
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "publication_id": pub["id"],
                        "doi": pub["doi"],
                        "title": pub["title"],
                        "page_count": extracted.get("page_count", 0),
                        "ocr_used": ocr_applied,
                        "grobid_used": grobid_applied,
                        "sections": sections,
                        "tables": tables,
                        "references": references,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )

            with get_session(db_url) as session:
                pdf_doc = PDFDocument(
                    publication_id=pub["id"],
                    file_path=pdf_path,
                    file_size=extracted.get("file_size", 0),
                    page_count=extracted.get("page_count", 0),
                    grobid_processed=grobid_applied,
                    ocr_used=ocr_applied,
                    text_extracted=True,
                    processing_status="completed",
                )
                pdf_doc.set_sections(sections)
                pdf_doc.set_tables(tables)
                pdf_doc.set_references(references)
                session.add(pdf_doc)

            stats["processed"] += 1
        except Exception as exc:
            logger.error("PDF processing failed for pub %s: %s", pub["id"], exc)
            stats["failed"] += 1
            with get_session(db_url) as session:
                session.add(
                    PDFDocument(
                        publication_id=pub["id"],
                        file_path=pdf_path or "",
                        processing_status="failed",
                        error_message=str(exc),
                    )
                )

    with get_session(db_url) as session:
        cp = get_or_create_checkpoint(session, "pdf_processing")
        cp.status = "completed"
        cp.processed_items = stats["processed"]
        cp.error_count = stats["failed"]
        cp.completed_at = datetime.now(timezone.utc)

    print_summary("pdf_processing", stats)
    return stats


def run_extraction(
    config: Dict[str, Any],
    db_url: str,
    device: str,
    limit: Optional[int],
    resume: bool,
) -> Dict[str, Any]:
    """Stage 4: Knowledge extraction (GLiNER + rule NER, OntoGPT SPIRES, Pint measurements, relations)."""
    from extraction.entity_extractor import EntityExtractor
    from extraction.evidence_validator import EvidenceValidator
    from extraction.measurement_extractor import MeasurementExtractor
    from extraction.ontogpt_extractor import OntoGPTExtractor
    from extraction.relation_extractor import RelationExtractor

    stats = {
        "documents_processed": 0,
        "entities_extracted": 0,
        "relations_extracted": 0,
        "measurements_extracted": 0,
        "ontogpt_extractions": 0,
        "validation_errors": 0,
        "failed": 0,
    }
    extracted_dir = os.path.join(PROJECT_ROOT, "data", "extracted")
    os.makedirs(extracted_dir, exist_ok=True)

    with get_session(db_url) as session:
        cp = get_or_create_checkpoint(session, "extraction")
        cp.status = "running"
        cp.started_at = datetime.now(timezone.utc)

    entity_extractor = EntityExtractor(device=device)
    measurement_extractor = MeasurementExtractor()
    relation_extractor = RelationExtractor()
    validator = EvidenceValidator()

    ontogpt_cfg = config.get("extraction", {}).get("ontogpt", {})
    ontogpt_extractor = (
        OntoGPTExtractor(model=ontogpt_cfg.get("model"))
        if ontogpt_cfg.get("enabled", True)
        else None
    )

    doc_items: List[Dict[str, Any]] = []
    with get_session(db_url) as session:
        query = session.query(PDFDocument).filter(
            PDFDocument.processing_status == "completed",
            PDFDocument.text_extracted == True,
        )
        if resume:
            done_pub_ids = [
                row[0]
                for row in session.query(ExtractedEntity.publication_id).distinct().all()
            ]
            if done_pub_ids:
                query = query.filter(PDFDocument.publication_id.notin_(done_pub_ids))
        docs = query.limit(limit).all() if limit else query.all()
        for doc in docs:
            pub = session.get(Publication, doc.publication_id)
            doc_items.append({
                "doc_id": doc.id,
                "pub_id": doc.publication_id,
                "doi": pub.doi if pub else None,
                "ecosystem": pub.ecosystem if pub else None,
                "sections": doc.get_sections(),
            })

    try:
        for item in doc_items:
            pub_id = item["pub_id"]
            doi = item["doi"]
            sections = item["sections"] or {}
            page_spans = sections.get("_page_spans", {}) if isinstance(sections, dict) else {}

            all_entities: List[Dict[str, Any]] = []
            all_relations: List[Dict[str, Any]] = []
            all_measurements: List[Any] = []
            ontogpt_payload: Optional[Dict[str, Any]] = None

            try:
                for section_name, text in sections.items():
                    if section_name.startswith("_") or not isinstance(text, str) or len(text.strip()) < 20:
                        continue
                    sec_pages = page_spans.get(section_name) or []
                    first_page = sec_pages[0] if sec_pages else None

                    entities = entity_extractor.extract_all(
                        text,
                        section=section_name,
                        page_number=first_page,
                        source_doi=doi,
                    )
                    measurements = measurement_extractor.extract(
                        text,
                        source_info={
                            "doi": doi,
                            "section": section_name,
                            "page": first_page,
                            "pub_id": pub_id,
                            "ecosystem": item["ecosystem"],
                        },
                    )
                    relations = relation_extractor.extract(
                        text,
                        entities,
                        section=section_name,
                        page_number=first_page,
                        source_doi=doi,
                    )

                    all_entities.extend(entities)
                    all_measurements.extend(measurements)
                    all_relations.extend(relations)

                # Optional OntoGPT SPIRES extraction on abstract + results
                if ontogpt_extractor is not None and ontogpt_extractor.is_llm_configured():
                    combined_text = "\n\n".join(
                        str(sections.get(s, ""))
                        for s in ("abstract", "results", "conclusion", "body")
                        if sections.get(s)
                    )
                    if combined_text.strip():
                        og_res = ontogpt_extractor.extract(combined_text)
                        ontogpt_payload = og_res.model_dump()
                        if og_res.status == "success":
                            stats["ontogpt_extractions"] += 1
                            all_entities.extend(
                                ontogpt_extractor.to_entity_dicts(
                                    og_res, section="ontogpt_spires", source_doi=doi
                                )
                            )

                val_report = validator.validate_extraction_batch(
                    all_entities, all_relations, all_measurements
                )
                stats["validation_errors"] += (
                    val_report["entities"]["invalid"]
                    + val_report["relations"]["invalid"]
                    + val_report["measurements"]["invalid"]
                )

                # Persist valid records to SQLite
                with get_session(db_url) as session:
                    for ent in all_entities:
                        if not validator.validate_entity(ent)["valid"]:
                            continue
                        session.add(
                            ExtractedEntity(
                                publication_id=pub_id,
                                entity_type=ent["label"],
                                entity_text=ent["text"],
                                normalized_text=ent.get("normalized"),
                                section=ent.get("section"),
                                page_number=ent.get("page_number"),
                                evidence_text=ent.get("evidence_text"),
                                source_doi=doi,
                                confidence=ent.get("score"),
                                extraction_model=ent.get("model", "gliner"),
                                validation_status="valid",
                            )
                        )
                    for rel in all_relations:
                        if not validator.validate_relation(rel)["valid"]:
                            continue
                        session.add(
                            ExtractedRelation(
                                publication_id=pub_id,
                                predicate=rel["predicate"],
                                subject_text=rel.get("subject_text"),
                                object_text=rel.get("object_text"),
                                evidence_text=rel.get("evidence_text"),
                                section=rel.get("section"),
                                page_number=rel.get("page_number"),
                                confidence=rel.get("confidence"),
                                relation_type=rel.get("type", "explicit"),
                                extraction_model=rel.get("extraction_model", "pattern_based"),
                            )
                        )
                    for m in all_measurements:
                        if not validator.validate_measurement(m)["valid"]:
                            continue
                        session.add(
                            ExtractedMeasurement(
                                publication_id=pub_id,
                                parameter_type=m.parameter_type,
                                raw_value=m.raw_value,
                                raw_unit=m.raw_unit,
                                normalized_value=m.normalized_value,
                                normalized_unit=m.normalized_unit,
                                value_min=m.value_min,
                                value_max=m.value_max,
                                value_mean=m.value_mean,
                                value_std=m.value_std,
                                ecosystem=m.ecosystem or item["ecosystem"],
                                species=m.species,
                                geographic_location=m.geographic_location,
                                sampling_depth=m.sampling_depth,
                                measurement_method=m.measurement_method,
                                source_page=m.source_page,
                                section=m.section,
                                evidence_text=m.evidence_text,
                                confidence=m.confidence,
                                ambiguous=m.ambiguous,
                                validation_status=m.validation_status,
                                extraction_model="regex+pint",
                            )
                        )

                # Save evidence-backed structured JSON per publication
                json_out = os.path.join(extracted_dir, f"pub_{pub_id}_extracted.json")
                with open(json_out, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "publication_id": pub_id,
                            "doi": doi,
                            "entities": all_entities,
                            "relations": all_relations,
                            "measurements": [m.model_dump() for m in all_measurements],
                            "ontogpt": ontogpt_payload,
                            "validation_summary": val_report,
                        },
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )

                stats["documents_processed"] += 1
                stats["entities_extracted"] += len(all_entities)
                stats["relations_extracted"] += len(all_relations)
                stats["measurements_extracted"] += len(all_measurements)
            except Exception as exc:
                logger.error("Extraction failed for pub %s: %s", pub_id, exc)
                stats["failed"] += 1
    finally:
        entity_extractor.cleanup()

    with get_session(db_url) as session:
        cp = get_or_create_checkpoint(session, "extraction")
        cp.status = "completed"
        cp.processed_items = stats["documents_processed"]
        cp.error_count = stats["failed"]
        cp.completed_at = datetime.now(timezone.utc)

    print_summary("extraction", stats)
    return stats


def run_ontology(config: Dict[str, Any], db_url: str) -> Dict[str, Any]:
    """Stage 5: Generate OWL 2, Turtle, and JSON-LD Blue Carbon ontology files."""
    from ontology.ontology_builder import BlueCarbonOntologyBuilder

    output_dir = os.path.join(PROJECT_ROOT, "ontology")
    builder = BlueCarbonOntologyBuilder(
        base_iri=config.get("ontology", {}).get("base_iri", "http://purl.org/bluecarbon/ontology/")
    )
    builder.build()
    formats = config.get("ontology", {}).get("output_formats", ["owl", "ttl", "jsonld"])
    paths = builder.save(output_dir, formats)

    stats: Dict[str, Any] = {"files_generated": len(paths), "formats": formats, "output_dir": output_dir}
    for fmt, path in paths.items():
        stats[f"file_{fmt}"] = path

    with get_session(db_url) as session:
        cp = get_or_create_checkpoint(session, "ontology")
        cp.status = "completed"
        cp.processed_items = len(paths)
        cp.completed_at = datetime.now(timezone.utc)

    print_summary("ontology", stats)
    return stats


def run_knowledge_graph(config: Dict[str, Any], db_url: str) -> Dict[str, Any]:
    """Stage 6: Construct RDF knowledge graph with provenance."""
    from knowledge_graph.rdf_generator import RDFGenerator

    output_dir = os.path.join(PROJECT_ROOT, "data", "rdf")
    ontology_path = os.path.join(PROJECT_ROOT, "ontology", "blue_carbon.ttl")
    if not os.path.exists(ontology_path):
        run_ontology(config, db_url)

    generator = RDFGenerator(config=config, db_url=db_url, ontology_path=ontology_path)
    stats = generator.generate(output_dir)

    with get_session(db_url) as session:
        cp = get_or_create_checkpoint(session, "knowledge_graph")
        cp.status = "completed"
        cp.processed_items = stats.get("total_triples", 0)
        cp.completed_at = datetime.now(timezone.utc)

    print_summary("knowledge_graph", stats)
    return stats


def run_validation(config: Dict[str, Any], db_url: str) -> Dict[str, Any]:
    """Stage 7: Validate OWL consistency, PySHACL conformance, and SPARQL competency questions."""
    from evaluation.graph_evaluation import GraphEvaluator
    from evaluation.ontology_validation import OntologyValidator
    from knowledge_graph.graph_validator import GraphValidator

    stats: Dict[str, Any] = {"shacl_valid": False, "owl_consistent": False, "sparql_tests": 0}
    ontology_path = os.path.join(PROJECT_ROOT, "ontology", "blue_carbon.owl")
    kg_path = os.path.join(PROJECT_ROOT, "data", "rdf", "blue_carbon_kg.ttl")
    shapes_path = os.path.join(PROJECT_ROOT, "knowledge_graph", "shacl_shapes.ttl")

    if os.path.exists(ontology_path):
        owl_report = OntologyValidator().validate_owl(ontology_path)
        stats["owl_consistent"] = owl_report.get("consistent", False)
        stats["owl_reasoner"] = owl_report.get("reasoner_status")
        stats["owl_classes"] = owl_report.get("class_count", 0)
        stats["owl_properties"] = owl_report.get("property_count", 0)

    if os.path.exists(kg_path):
        kg_validator = GraphValidator()
        kg_validator.load_graph(kg_path)
        if os.path.exists(shapes_path):
            shacl_report = kg_validator.validate_shacl(shapes_path)
            stats["shacl_valid"] = shacl_report.get("conforms", False)
            stats["shacl_violations"] = shacl_report.get("violation_count", 0)

        stats.update(kg_validator.generate_statistics())
        prov_stats = GraphEvaluator().check_provenance_completeness(kg_validator.graph)
        stats["provenance_completeness"] = prov_stats.get("completeness_ratio", 0.0)

        sparql_results = kg_validator.run_competency_queries()
        stats["sparql_tests"] = len(sparql_results)
        stats["sparql_passed"] = sum(1 for r in sparql_results.values() if r)

    with get_session(db_url) as session:
        cp = get_or_create_checkpoint(session, "validation")
        cp.status = "completed"
        cp.completed_at = datetime.now(timezone.utc)

    print_summary("validation", stats)
    return stats


# ===== CLI =====

@click.command()
@click.option(
    "--stage",
    type=click.Choice([
        "literature", "download", "pdf_processing", "extraction",
        "ontology", "knowledge_graph", "validation", "all",
    ]),
    required=True,
    help="Pipeline stage to execute.",
)
@click.option("--limit", type=int, default=None, help="Maximum records/documents to process.")
@click.option(
    "--ecosystem",
    type=click.Choice(["mangrove", "seagrass", "salt_marsh", "cross_ecosystem", "all"]),
    default="all",
    help="Target blue carbon ecosystem.",
)
@click.option("--resume", is_flag=True, default=False, help="Resume from saved checkpoints.")
@click.option("--device", type=click.Choice(["auto", "cpu", "cuda"]), default="auto", help="Compute device.")
@click.option("--workers", type=int, default=1, help="Worker count (default 1 for 16GB RAM laptop safety).")
@click.option("--config", "config_path", type=click.Path(), default=None, help="Path to YAML config.")
@click.option("--dry-run", is_flag=True, default=False, help="Dry-run API/download stages without DB writes.")
@click.option("--verbose", is_flag=True, default=False, help="Enable debug logging.")
def main(stage, limit, ecosystem, resume, device, workers, config_path, dry_run, verbose):
    """Blue Carbon Knowledge Graph - Pipeline CLI."""
    config = load_config(config_path)
    log_level = "DEBUG" if verbose else config.get("logging", {}).get("level", "INFO")
    log_file = os.path.join(PROJECT_ROOT, config.get("logging", {}).get("file", "logs/blue_carbon.log"))
    setup_logging(log_level, log_file)

    config["hardware"]["device"] = device
    config["hardware"]["max_pdf_workers"] = max(1, min(workers, 4))

    db_url = get_db_url(config)
    create_database(db_url)

    click.echo(f"\n{'=' * 60}")
    click.echo(f"  Blue Carbon Knowledge Graph v{config['project']['version']}")
    click.echo(f"  Stage: {stage} | Device: {device} | Ecosystem: {ecosystem} | Workers: {config['hardware']['max_pdf_workers']}")
    if dry_run:
        click.echo("  MODE: DRY RUN")
    click.echo(f"{'=' * 60}\n")

    start_time = time.time()
    stages_to_run = (
        ["literature", "download", "pdf_processing", "extraction", "ontology", "knowledge_graph", "validation"]
        if stage == "all"
        else [stage]
    )

    all_stats: Dict[str, Any] = {}
    for s in stages_to_run:
        logger.info("Starting stage: %s", s)
        try:
            if s == "literature":
                all_stats[s] = run_literature(config, db_url, ecosystem, limit, resume, dry_run)
            elif s == "download":
                all_stats[s] = run_download(config, db_url, limit, resume, dry_run)
            elif s == "pdf_processing":
                all_stats[s] = run_pdf_processing(config, db_url, limit, resume)
            elif s == "extraction":
                all_stats[s] = run_extraction(config, db_url, device, limit, resume)
            elif s == "ontology":
                all_stats[s] = run_ontology(config, db_url)
            elif s == "knowledge_graph":
                all_stats[s] = run_knowledge_graph(config, db_url)
            elif s == "validation":
                all_stats[s] = run_validation(config, db_url)
        except Exception as exc:
            logger.error("Stage %s failed: %s", s, exc, exc_info=True)
            all_stats[s] = {"error": str(exc)}

    elapsed = time.time() - start_time
    click.echo(f"\nTotal time: {elapsed:.1f}s")

    report_path = os.path.join(PROJECT_ROOT, "logs", f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        yaml.dump(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "stage": stage,
                "device": device,
                "ecosystem": ecosystem,
                "elapsed_seconds": round(elapsed, 2),
                "stats": all_stats,
            },
            f,
            default_flow_style=False,
        )
    click.echo(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
