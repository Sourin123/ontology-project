"""Tests for RDF knowledge graph generation, PROV-O provenance, PySHACL, SPARQL, and CLI."""
import os
from pathlib import Path

from click.testing import CliRunner
from rdflib import Graph, Namespace, RDF

from evaluation.graph_evaluation import GraphEvaluator
from knowledge_graph.graph_validator import GraphValidator
from knowledge_graph.rdf_generator import RDFGenerator
from ontology.ontology_builder import BlueCarbonOntologyBuilder


def test_rdf_generation_shacl_and_sparql(populated_db, tmp_path):
    ont_dir = tmp_path / "ontology"
    builder = BlueCarbonOntologyBuilder()
    builder.build()
    ont_paths = builder.save(str(ont_dir), ["owl", "ttl"])

    kg_dir = tmp_path / "rdf"
    generator = RDFGenerator(config={}, db_url=populated_db, ontology_path=ont_paths["ttl"])
    stats = generator.generate(str(kg_dir))

    assert stats["publications"] == 1
    assert stats["observations"] == 2
    assert stats["hypotheses_isolated"] == 1  # hypothesis NOT promoted to direct factual triple
    assert stats["total_triples"] > 50
    assert os.path.exists(stats["ttl_path"])

    validator = GraphValidator()
    g = validator.load_graph(stats["ttl_path"])

    # Verify hypothesis was NOT turned into a direct bc:performsProcess triple
    bc = Namespace("http://purl.org/bluecarbon/ontology/")
    assert (None, bc.performsProcess, None) not in g

    # SHACL validation
    shapes_path = str(Path(__file__).resolve().parent.parent / "knowledge_graph" / "shacl_shapes.ttl")
    shacl_res = validator.validate_shacl(shapes_path)
    assert shacl_res["conforms"] is True, shacl_res["report_text"]
    assert shacl_res["violation_count"] == 0

    # Provenance completeness
    prov_res = GraphEvaluator().check_provenance_completeness(g)
    assert prov_res["total_observations"] == 2
    assert prov_res["completeness_ratio"] == 1.0

    # SPARQL competency queries
    cqs = validator.run_competency_queries()
    assert len(cqs["cq1_mangrove_carbon_stocks"]) >= 1
    assert len(cqs["cq3_sequestration_rates"]) >= 1


def test_cli_ontology_stage(tmp_path):
    import main as cli_main

    cfg_path = tmp_path / "settings.yaml"
    db_file = tmp_path / "cli_test.db"
    cfg_path.write_text(
        f"""
project:
  name: "Test"
  version: "1.0.0"
hardware:
  device: "cpu"
database:
  url: "sqlite:///{db_file.as_posix()}"
ontology:
  base_iri: "http://purl.org/bluecarbon/ontology/"
  output_formats: ["owl", "ttl", "jsonld"]
logging:
  level: "INFO"
  file: "{(tmp_path / 'test.log').as_posix()}"
""",
        encoding="utf-8",
    )

    runner = CliRunner()
    res = runner.invoke(cli_main.main, ["--stage", "ontology", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    assert "STAGE: ONTOLOGY - SUMMARY" in res.output
