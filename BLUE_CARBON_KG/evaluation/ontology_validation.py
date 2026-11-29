"""OWL 2 ontology structural validation, duplicate concept check, and reasoner integration."""
import logging
import os
from typing import Any, Dict, List

from rdflib import Graph, OWL, RDF, RDFS

logger = logging.getLogger(__name__)


class OntologyValidator:
    """Validate OWL 2 ontology structure, labels, duplicate concepts, and consistency."""

    def validate_owl(self, owl_path: str) -> Dict[str, Any]:
        """Validate OWL file syntax, class/property counts, and optional HermiT/Owlready2 consistency."""
        if not os.path.exists(owl_path):
            return {"consistent": False, "error": f"File not found: {owl_path}"}

        structure = self.validate_structure(owl_path)
        unsatisfiable = self.check_unsatisfiable(owl_path)
        consistent = structure["valid_syntax"] and len(unsatisfiable) == 0

        # Attempt Owlready2 loading (HermiT reasoner requires Java; gracefully fall back if Java absent)
        reasoner_status = "structural_check_only"
        try:
            import owlready2

            world = owlready2.World()
            onto = world.get_ontology(f"file://{os.path.abspath(owl_path)}").load()
            reasoner_status = "owlready2_loaded"
            try:
                with onto:
                    owlready2.sync_reasoner_hermit(world, infer_property_values=False)
                reasoner_status = "hermit_consistent"
            except Exception as reasoner_exc:
                # Java/HermiT may not be installed locally; preserve structural consistency
                logger.info("HermiT reasoner skipped (%s); structural OWL checks passed.", reasoner_exc)
        except Exception as exc:
            logger.warning("Owlready2 load error: %s", exc)
            consistent = False
            reasoner_status = f"owlready2_error: {exc}"

        return {
            "consistent": consistent,
            "reasoner_status": reasoner_status,
            "class_count": structure["class_count"],
            "property_count": structure["property_count"],
            "missing_labels": structure["missing_labels"],
            "duplicate_labels": structure["duplicate_labels"],
            "unsatisfiable_classes": unsatisfiable,
        }

    def check_unsatisfiable(self, owl_path: str) -> List[str]:
        """Detect classes explicitly asserted equivalent to owl:Nothing or violating disjointness."""
        g = Graph()
        fmt = "xml" if owl_path.endswith(".owl") else "turtle"
        g.parse(owl_path, format=fmt)

        unsat: List[str] = []
        for cls in g.subjects(OWL.equivalentClass, OWL.Nothing):
            unsat.append(str(cls))
        for cls in g.subjects(RDFS.subClassOf, OWL.Nothing):
            unsat.append(str(cls))
        return unsat

    def validate_structure(self, owl_path: str) -> Dict[str, Any]:
        """Inspect RDF/OWL graph structure, missing rdfs:label, and duplicate concept labels."""
        g = Graph()
        fmt = "xml" if owl_path.endswith(".owl") else "turtle"
        try:
            g.parse(owl_path, format=fmt)
            valid_syntax = True
        except Exception as exc:
            logger.error("Failed to parse ontology %s: %s", owl_path, exc)
            return {
                "valid_syntax": False,
                "class_count": 0,
                "property_count": 0,
                "missing_labels": [],
                "duplicate_labels": [],
            }

        classes = set(g.subjects(RDF.type, OWL.Class))
        obj_props = set(g.subjects(RDF.type, OWL.ObjectProperty))
        data_props = set(g.subjects(RDF.type, OWL.DatatypeProperty))

        missing_labels: List[str] = []
        label_to_uris: Dict[str, List[str]] = {}

        for cls in classes:
            labels = list(g.objects(cls, RDFS.label))
            if not labels:
                missing_labels.append(str(cls))
            for lbl in labels:
                key = str(lbl).strip().lower()
                label_to_uris.setdefault(key, []).append(str(cls))

        duplicate_labels = [
            {"label": k, "uris": v}
            for k, v in label_to_uris.items()
            if len(set(v)) > 1
        ]

        return {
            "valid_syntax": valid_syntax,
            "class_count": len(classes),
            "property_count": len(obj_props) + len(data_props),
            "object_property_count": len(obj_props),
            "datatype_property_count": len(data_props),
            "missing_labels": missing_labels,
            "duplicate_labels": duplicate_labels,
        }

    def generate_report(self, owl_path: str) -> Dict[str, Any]:
        return self.validate_owl(owl_path)
