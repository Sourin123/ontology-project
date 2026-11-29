"""Knowledge graph validation: PySHACL, OWL consistency, SPARQL competency questions."""
import logging
import os
from typing import Any, Dict, List, Optional

from rdflib import Graph, Namespace, RDF, OWL

logger = logging.getLogger(__name__)

COMPETENCY_QUERIES: Dict[str, str] = {
    "cq1_mangrove_carbon_stocks": """
        PREFIX bc: <http://purl.org/bluecarbon/ontology/>
        SELECT ?obs ?val ?unit ?paper WHERE {
            ?obs a bc:ScientificObservation ;
                 bc:concernsEcosystem ?eco ;
                 bc:hasValue ?val ;
                 bc:hasUnit ?unit ;
                 bc:reportedIn ?paper .
            ?eco a bc:Mangrove .
        }
    """,
    "cq2_seagrass_soc_studies": """
        PREFIX bc: <http://purl.org/bluecarbon/ontology/>
        SELECT ?obs ?paper ?val ?unit WHERE {
            ?obs a bc:ScientificObservation ;
                 bc:concernsEcosystem ?eco ;
                 bc:measures ?param ;
                 bc:reportedIn ?paper .
            ?eco a bc:SeagrassMeadow .
            OPTIONAL { ?obs bc:hasValue ?val ; bc:hasUnit ?unit . }
        }
    """,
    "cq3_sequestration_rates": """
        PREFIX bc: <http://purl.org/bluecarbon/ontology/>
        SELECT ?obs ?paramType ?val ?unit WHERE {
            ?obs a bc:ScientificObservation ;
                 bc:hasParameterType ?paramType ;
                 bc:hasValue ?val ;
                 bc:hasUnit ?unit .
            FILTER(CONTAINS(LCASE(?paramType), "sequestration") || CONTAINS(LCASE(?paramType), "burial"))
        }
    """,
    "cq4_environmental_influences": """
        PREFIX bc: <http://purl.org/bluecarbon/ontology/>
        SELECT ?target ?factor WHERE {
            ?target bc:influencedBy ?factor .
        }
    """,
    "cq5_measurement_methods": """
        PREFIX bc: <http://purl.org/bluecarbon/ontology/>
        SELECT DISTINCT ?obs ?method ?label WHERE {
            ?obs bc:usesMethod ?method .
            ?method bc:hasLabel ?label .
        }
    """,
}


class GraphValidator:
    """Validate generated RDF knowledge graphs using PySHACL and SPARQL competency questions."""

    def __init__(self, graph: Optional[Graph] = None) -> None:
        self.graph = graph or Graph()

    def load_graph(self, path: str) -> Graph:
        fmt = "xml" if path.endswith(".owl") else "turtle"
        self.graph = Graph()
        self.graph.parse(path, format=fmt)
        return self.graph

    def validate_shacl(self, shapes_path: str) -> Dict[str, Any]:
        """Run PySHACL validation against *shapes_path*."""
        if not os.path.exists(shapes_path):
            return {"conforms": False, "violation_count": 1, "report_text": f"Shapes file missing: {shapes_path}"}

        try:
            from pyshacl import validate
        except ImportError as exc:
            return {"conforms": False, "violation_count": 1, "report_text": f"pyshacl not installed: {exc}"}

        shapes_graph = Graph()
        shapes_graph.parse(shapes_path, format="turtle")

        conforms, results_graph, results_text = validate(
            data_graph=self.graph,
            shacl_graph=shapes_graph,
            inference="rdfs",
            abort_on_first=False,
        )

        SH = Namespace("http://www.w3.org/ns/shacl#")
        violations = list(results_graph.subjects(RDF.type, SH.ValidationResult))
        return {
            "conforms": bool(conforms),
            "violation_count": len(violations),
            "report_text": results_text,
        }

    def check_consistency(self, ontology_path: str) -> Dict[str, Any]:
        """Check OWL ontology consistency via owlready2 or structural fallback."""
        from evaluation.ontology_validation import OntologyValidator

        return OntologyValidator().validate_owl(ontology_path)

    def run_competency_queries(self, graph: Optional[Graph] = None) -> Dict[str, List[Dict[str, Any]]]:
        """Execute SPARQL competency questions and return bindings per query."""
        target = graph or self.graph
        results: Dict[str, List[Dict[str, Any]]] = {}
        for name, query in COMPETENCY_QUERIES.items():
            try:
                qres = target.query(query)
                rows = []
                for row in qres:
                    rows.append({str(var): str(val) for var, val in zip(qres.vars, row) if val is not None})
                results[name] = rows
            except Exception as exc:
                logger.error("SPARQL competency query '%s' failed: %s", name, exc)
                results[name] = []
        return results

    def generate_statistics(self, graph: Optional[Graph] = None) -> Dict[str, int]:
        """Count triples, classes, individuals, papers, and observations."""
        target = graph or self.graph
        bc = Namespace("http://purl.org/bluecarbon/ontology/")
        return {
            "total_triples": len(target),
            "owl_classes": len(set(target.subjects(RDF.type, OWL.Class))),
            "research_papers": len(set(target.subjects(RDF.type, bc.ResearchPaper))),
            "observations": len(set(target.subjects(RDF.type, bc.ScientificObservation))),
            "evidence_spans": len(set(target.subjects(RDF.type, bc.EvidenceSpan))),
        }

    def generate_validation_report(self, shapes_path: str, ontology_path: Optional[str] = None) -> Dict[str, Any]:
        """Produce a comprehensive validation report."""
        report: Dict[str, Any] = {
            "statistics": self.generate_statistics(),
            "shacl": self.validate_shacl(shapes_path),
            "competency_questions": {
                k: len(v) for k, v in self.run_competency_queries().items()
            },
        }
        if ontology_path and os.path.exists(ontology_path):
            report["ontology_consistency"] = self.check_consistency(ontology_path)
        return report
