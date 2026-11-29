"""Knowledge graph quality evaluation: triple counts, provenance completeness, SPARQL tests."""
import logging
from typing import Any, Dict

from rdflib import Graph, Namespace, RDF

from knowledge_graph.graph_validator import GraphValidator

logger = logging.getLogger(__name__)

PROV = Namespace("http://www.w3.org/ns/prov#")
BC = Namespace("http://purl.org/bluecarbon/ontology/")


class GraphEvaluator:
    """Evaluate constructed Blue Carbon RDF knowledge graphs."""

    def compute_statistics(self, graph: Graph) -> Dict[str, int]:
        return GraphValidator(graph).generate_statistics()

    def check_provenance_completeness(self, graph: Graph) -> Dict[str, Any]:
        """Compute share of ScientificObservations carrying both paper link and verbatim evidence."""
        observations = list(set(graph.subjects(RDF.type, BC.ScientificObservation)))
        if not observations:
            return {
                "total_observations": 0,
                "with_paper": 0,
                "with_evidence_span": 0,
                "with_prov_activity": 0,
                "completeness_ratio": 1.0,
            }

        with_paper = sum(1 for obs in observations if (obs, BC.reportedIn, None) in graph)
        with_evidence = sum(1 for obs in observations if (obs, BC.supportedByEvidence, None) in graph)
        with_activity = sum(1 for obs in observations if (obs, PROV.wasGeneratedBy, None) in graph)
        complete = sum(
            1
            for obs in observations
            if (obs, BC.reportedIn, None) in graph
            and (obs, BC.supportedByEvidence, None) in graph
            and (obs, PROV.wasGeneratedBy, None) in graph
        )

        return {
            "total_observations": len(observations),
            "with_paper": with_paper,
            "with_evidence_span": with_evidence,
            "with_prov_activity": with_activity,
            "completeness_ratio": round(complete / len(observations), 4),
        }

    def run_sparql_tests(self, graph: Graph) -> Dict[str, Any]:
        results = GraphValidator(graph).run_competency_queries()
        return {
            "queries": {k: len(v) for k, v in results.items()},
            "non_empty_queries": sum(1 for v in results.values() if v),
            "total_queries": len(results),
        }

    def generate_report(self, graph: Graph, shapes_path: str) -> Dict[str, Any]:
        validator = GraphValidator(graph)
        return {
            "statistics": self.compute_statistics(graph),
            "provenance": self.check_provenance_completeness(graph),
            "shacl": validator.validate_shacl(shapes_path),
            "sparql_tests": self.run_sparql_tests(graph),
        }
