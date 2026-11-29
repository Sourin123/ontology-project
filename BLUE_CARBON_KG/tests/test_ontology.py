"""Tests for Blue Carbon OWL 2 ontology generation, mapping, resolution, and validation."""
import os

from rdflib import Graph, Namespace, OWL, RDF, RDFS

from evaluation.ontology_validation import OntologyValidator
from ontology.entity_resolver import EntityResolver
from ontology.ontology_builder import BlueCarbonOntologyBuilder
from ontology.ontology_mapper import OntologyMapper


def test_ontology_builder_and_formats(tmp_path):
    builder = BlueCarbonOntologyBuilder()
    g = builder.build()
    bc = Namespace("http://purl.org/bluecarbon/ontology/")

    # Core hierarchy assertions
    assert (bc.Ecosystem, RDFS.subClassOf, bc.BlueCarbonEntity) in g
    assert (bc.Mangrove, RDFS.subClassOf, bc.Ecosystem) in g
    assert (bc.SeagrassMeadow, RDFS.subClassOf, bc.Ecosystem) in g
    assert (bc.SaltMarsh, RDFS.subClassOf, bc.Ecosystem) in g
    assert (bc.SoilOrganicCarbon, RDFS.subClassOf, bc.CarbonPool) in g
    assert (bc.CarbonSequestration, RDFS.subClassOf, bc.CarbonProcess) in g
    assert (bc.ScientificObservation, RDF.type, OWL.Class) in g
    assert (bc.hasCarbonPool, RDF.type, OWL.ObjectProperty) in g
    assert (bc.hasValue, RDF.type, OWL.DatatypeProperty) in g

    saved = builder.save(str(tmp_path), ["owl", "ttl", "jsonld"])
    assert set(saved.keys()) == {"owl", "ttl", "jsonld"}
    for fmt, path in saved.items():
        assert os.path.exists(path)
        assert os.path.getsize(path) > 500

    # Validate OWL syntax, labels, and consistency
    report = OntologyValidator().validate_owl(saved["owl"])
    assert report["consistent"] is True
    assert report["class_count"] >= 25
    assert report["property_count"] >= 25
    assert report["missing_labels"] == []
    assert report["unsatisfiable_classes"] == []


def test_entity_resolver_and_ontology_mapper():
    resolver = EntityResolver()
    resolved = resolver.resolve([
        {"text": "mangrove forests", "label": "Ecosystem"},
        {"text": "SOC", "label": "CarbonPool"},
        {"text": "rhizophora apiculata", "label": "Species"},
    ])
    assert resolved["mangrove forests"]["canonical_label"] == "Mangrove"
    assert resolved["soc"]["canonical_label"] == "SoilOrganicCarbon"
    assert resolved["rhizophora apiculata"]["canonical_label"] == "Rhizophora apiculata"

    mapper = OntologyMapper()
    assert str(mapper.map_entity({"text": "mangrove forest", "label": "Ecosystem"})).endswith("Mangrove")
    assert str(mapper.map_entity({"text": "soil organic carbon", "label": "CarbonPool"})).endswith("SoilOrganicCarbon")
    assert str(mapper.map_relation({"predicate": "hasCarbonPool"})).endswith("hasCarbonPool")
