"""RDF Knowledge Graph builder from SQLite extraction records."""
import hashlib
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set, Tuple

from rdflib import Graph, Literal, Namespace, OWL, RDF, RDFS, URIRef, XSD

from config.database import (
    ExtractedEntity,
    ExtractedMeasurement,
    ExtractedRelation,
    Publication,
    RDFTriple,
    get_session,
)
from knowledge_graph.provenance import ProvenanceGenerator
from ontology.entity_resolver import EntityResolver
from ontology.ontology_mapper import OntologyMapper

logger = logging.getLogger(__name__)

PROV = Namespace("http://www.w3.org/ns/prov#")
SOSA = Namespace("http://www.w3.org/ns/sosa/")
QUDT = Namespace("http://qudt.org/schema/qudt/")
DCTERMS = Namespace("http://purl.org/dc/terms/")


class RDFGenerator:
    """Populate Blue Carbon Ontology individuals and evidence-grounded triples."""

    def __init__(
        self,
        config: Dict[str, Any],
        db_url: str,
        ontology_path: Optional[str] = None,
    ) -> None:
        self.config = config
        self.db_url = db_url
        self.ontology_path = ontology_path
        ont_base = config.get("ontology", {}).get("base_iri", "http://purl.org/bluecarbon/ontology/")
        kg_base = config.get("knowledge_graph", {}).get("base_iri", "http://purl.org/bluecarbon/kg/")
        self.bc_base = ont_base if ont_base.endswith(("/", "#")) else ont_base + "/"
        self.kg_base = kg_base if kg_base.endswith(("/", "#")) else kg_base + "/"

        self.bc = Namespace(self.bc_base)
        self.kg = Namespace(self.kg_base)
        self.mapper = OntologyMapper(self.bc_base)
        self.resolver = EntityResolver()
        self.provenance = ProvenanceGenerator(self.kg_base, self.bc_base)

    def _mint_paper_uri(self, pub: Publication) -> URIRef:
        if pub.doi:
            slug = self.resolver.slugify(pub.doi)
            return self.kg[f"paper_{slug}"]
        return self.kg[f"paper_id_{pub.id}"]

    def _mint_entity_uri(self, entity_type: str, canonical_label: str) -> URIRef:
        slug = f"{self.resolver.slugify(entity_type)}_{self.resolver.slugify(canonical_label)}"
        return self.kg[slug]

    def generate(self, output_dir: str, include_hypotheses_as_facts: bool = False) -> Dict[str, Any]:
        """Build the RDFLib knowledge graph, persist triple records, and serialize outputs."""
        os.makedirs(output_dir, exist_ok=True)
        g = Graph()
        g.bind("bc", self.bc)
        g.bind("kg", self.kg)
        g.bind("prov", PROV)
        g.bind("sosa", SOSA)
        g.bind("qudt", QUDT)
        g.bind("dcterms", DCTERMS)

        if self.ontology_path and os.path.exists(self.ontology_path):
            fmt = "xml" if self.ontology_path.endswith(".owl") else "turtle"
            g.parse(self.ontology_path, format=fmt)

        ontology_triple_count = len(g)
        seen_assertions: Set[Tuple[str, str, str]] = set()
        stats = {
            "publications": 0,
            "entities": 0,
            "relations": 0,
            "hypotheses_isolated": 0,
            "observations": 0,
            "duplicate_assertions_skipped": 0,
            "total_triples": 0,
        }

        def add_unique(s, p, o, pub_id: Optional[int] = None, triple_records=None):
            key = (str(s), str(p), str(o))
            if key in seen_assertions:
                stats["duplicate_assertions_skipped"] += 1
                return False
            seen_assertions.add(key)
            g.add((s, p, o))
            if triple_records is not None:
                triple_records.append(
                    RDFTriple(
                        subject_uri=str(s),
                        predicate_uri=str(p),
                        object_uri_or_literal=str(o),
                        graph_uri=self.kg_base,
                        source_publication_id=pub_id,
                    )
                )
            return True

        new_triple_rows = []
        with get_session(self.db_url) as session:
            pubs = session.query(Publication).filter(Publication.is_duplicate == False).all()
            for pub in pubs:
                paper_uri = self._mint_paper_uri(pub)
                add_unique(paper_uri, RDF.type, self.bc.ResearchPaper, pub.id, new_triple_rows)
                add_unique(paper_uri, self.bc.hasTitle, Literal(pub.title or "Untitled"), pub.id, new_triple_rows)
                add_unique(paper_uri, self.bc.hasLabel, Literal(pub.title or "Untitled"), pub.id, new_triple_rows)
                if pub.doi:
                    add_unique(paper_uri, self.bc.hasDOI, Literal(pub.doi), pub.id, new_triple_rows)
                if pub.year:
                    add_unique(paper_uri, self.bc.hasYear, Literal(int(pub.year), datatype=XSD.integer), pub.id, new_triple_rows)
                if pub.journal:
                    add_unique(paper_uri, self.bc.hasJournal, Literal(pub.journal), pub.id, new_triple_rows)
                stats["publications"] += 1

                # Entities
                entities = session.query(ExtractedEntity).filter_by(publication_id=pub.id).all()
                entity_uri_by_text: Dict[str, URIRef] = {}
                for ent in entities:
                    canon_lbl = self.resolver.canonical_name(ent.entity_text, ent.entity_type)
                    ent_uri = self._mint_entity_uri(ent.entity_type, canon_lbl)
                    entity_uri_by_text[ent.entity_text.lower().strip()] = ent_uri
                    cls_uri = self.mapper.map_entity({"text": ent.entity_text, "label": ent.entity_type})
                    add_unique(ent_uri, RDF.type, cls_uri, pub.id, new_triple_rows)
                    add_unique(ent_uri, RDFS.label, Literal(canon_lbl), pub.id, new_triple_rows)
                    add_unique(ent_uri, self.bc.hasLabel, Literal(canon_lbl), pub.id, new_triple_rows)
                    self.provenance.add_extraction_provenance(
                        g,
                        ent_uri,
                        paper_uri=paper_uri,
                        source_doi=pub.doi,
                        model=ent.extraction_model,
                        timestamp=ent.extraction_timestamp.isoformat() if ent.extraction_timestamp else None,
                        evidence_text=getattr(ent, "evidence_text", None),
                        section=ent.section,
                        page_number=ent.page_number,
                    )
                    stats["entities"] += 1

                # Relations (never convert hypotheses/speculations into factual direct triples)
                relations = session.query(ExtractedRelation).filter_by(publication_id=pub.id).all()
                for rel in relations:
                    epistemic = (rel.relation_type or "explicit").lower()
                    if epistemic in ("hypothesis", "hypothetical", "model_inferred") and not include_hypotheses_as_facts:
                        # Record as a provenance-tagged candidate claim individual instead of an established fact triple
                        claim_hash = hashlib.md5(f"{pub.id}|{rel.subject_text}|{rel.predicate}|{rel.object_text}".encode()).hexdigest()[:12]
                        claim_uri = self.kg[f"claim_{claim_hash}"]
                        add_unique(claim_uri, RDF.type, self.bc.EvidenceSpan, pub.id, new_triple_rows)
                        add_unique(claim_uri, self.bc.hasEpistemicStatus, Literal(epistemic), pub.id, new_triple_rows)
                        if rel.evidence_text:
                            add_unique(claim_uri, self.bc.hasEvidenceText, Literal(rel.evidence_text), pub.id, new_triple_rows)
                        add_unique(claim_uri, self.bc.reportedIn, paper_uri, pub.id, new_triple_rows)
                        stats["hypotheses_isolated"] += 1
                        continue

                    pred_uri = self.mapper.map_relation({"predicate": rel.predicate})
                    if pred_uri is None:
                        continue
                    subj_txt = (rel.subject_text or "").lower().strip()
                    obj_txt = (rel.object_text or "").lower().strip()
                    subj_uri = entity_uri_by_text.get(subj_txt) or self._mint_entity_uri("Entity", rel.subject_text or "unknown")
                    obj_uri = entity_uri_by_text.get(obj_txt) or self._mint_entity_uri("Entity", rel.object_text or "unknown")
                    add_unique(subj_uri, pred_uri, obj_uri, pub.id, new_triple_rows)
                    stats["relations"] += 1

                # Measurements -> separate ScientificObservation individual per reported measurement
                measurements = session.query(ExtractedMeasurement).filter_by(publication_id=pub.id).all()
                for meas in measurements:
                    obs_uri = self.kg[f"obs_{pub.id}_{meas.id}"]
                    meas_uri = self.kg[f"meas_{pub.id}_{meas.id}"]
                    mapped = self.mapper.map_measurement({
                        "parameter_type": meas.parameter_type,
                        "ecosystem": meas.ecosystem,
                    })
                    add_unique(obs_uri, RDF.type, self.bc.ScientificObservation, pub.id, new_triple_rows)
                    add_unique(obs_uri, RDF.type, SOSA.Observation, pub.id, new_triple_rows)
                    add_unique(obs_uri, self.bc.hasParameterType, Literal(meas.parameter_type), pub.id, new_triple_rows)
                    add_unique(obs_uri, self.bc.reportedIn, paper_uri, pub.id, new_triple_rows)
                    add_unique(obs_uri, self.bc.hasMeasurement, meas_uri, pub.id, new_triple_rows)

                    add_unique(meas_uri, RDF.type, self.bc.Measurement, pub.id, new_triple_rows)
                    add_unique(meas_uri, self.bc.hasRawValue, Literal(str(meas.raw_value)), pub.id, new_triple_rows)
                    if meas.raw_unit:
                        add_unique(meas_uri, self.bc.hasRawUnit, Literal(str(meas.raw_unit)), pub.id, new_triple_rows)

                    num_val = meas.normalized_value if meas.normalized_value is not None else meas.value_mean
                    if num_val is not None:
                        add_unique(obs_uri, self.bc.hasValue, Literal(float(num_val), datatype=XSD.float), pub.id, new_triple_rows)
                        add_unique(meas_uri, QUDT.numericValue, Literal(float(num_val), datatype=XSD.float), pub.id, new_triple_rows)
                    unit_str = meas.normalized_unit or meas.raw_unit or "dimensionless"
                    add_unique(obs_uri, self.bc.hasUnit, Literal(unit_str), pub.id, new_triple_rows)

                    # Ecosystem link
                    if meas.ecosystem:
                        eco_lbl = self.resolver.canonical_name(meas.ecosystem, "Ecosystem")
                        eco_uri = self._mint_entity_uri("Ecosystem", eco_lbl)
                        eco_cls = mapped["ecosystem_class"] or self.bc.Ecosystem
                        add_unique(eco_uri, RDF.type, eco_cls, pub.id, new_triple_rows)
                        add_unique(eco_uri, RDFS.label, Literal(eco_lbl), pub.id, new_triple_rows)
                        add_unique(obs_uri, self.bc.concernsEcosystem, eco_uri, pub.id, new_triple_rows)

                    # Parameter target link (CarbonPool / EnvironmentalFactor)
                    param_uri = self._mint_entity_uri("Parameter", meas.parameter_type)
                    add_unique(param_uri, RDF.type, mapped["parameter_class"], pub.id, new_triple_rows)
                    add_unique(param_uri, RDFS.label, Literal(meas.parameter_type), pub.id, new_triple_rows)
                    add_unique(obs_uri, self.bc.measures, param_uri, pub.id, new_triple_rows)

                    if meas.sampling_depth:
                        add_unique(obs_uri, self.bc.hasSamplingDepth, Literal(meas.sampling_depth), pub.id, new_triple_rows)
                    if meas.measurement_method:
                        meth_uri = self._mint_entity_uri("MeasurementMethod", meas.measurement_method)
                        add_unique(meth_uri, RDF.type, self.bc.MeasurementMethod, pub.id, new_triple_rows)
                        add_unique(meth_uri, self.bc.hasLabel, Literal(meas.measurement_method), pub.id, new_triple_rows)
                        add_unique(obs_uri, self.bc.usesMethod, meth_uri, pub.id, new_triple_rows)
                    if meas.geographic_location:
                        loc_uri = self._mint_entity_uri("GeographicEntity", meas.geographic_location)
                        add_unique(loc_uri, RDF.type, self.bc.GeographicEntity, pub.id, new_triple_rows)
                        add_unique(loc_uri, RDFS.label, Literal(meas.geographic_location), pub.id, new_triple_rows)
                        add_unique(obs_uri, self.bc.locatedIn, loc_uri, pub.id, new_triple_rows)
                    if meas.species:
                        sp_lbl = self.resolver.canonical_name(meas.species, "Species")
                        sp_uri = self._mint_entity_uri("Species", sp_lbl)
                        add_unique(sp_uri, RDF.type, self.bc.Species, pub.id, new_triple_rows)
                        add_unique(sp_uri, self.bc.hasScientificName, Literal(sp_lbl), pub.id, new_triple_rows)
                        add_unique(obs_uri, self.bc.hasSpecies, sp_uri, pub.id, new_triple_rows)
                    if getattr(meas, "ambiguous", False):
                        add_unique(obs_uri, self.bc.isAmbiguous, Literal(True, datatype=XSD.boolean), pub.id, new_triple_rows)

                    self.provenance.add_extraction_provenance(
                        g,
                        obs_uri,
                        paper_uri=paper_uri,
                        source_doi=pub.doi,
                        model=meas.extraction_model,
                        timestamp=meas.extraction_timestamp.isoformat() if meas.extraction_timestamp else None,
                        evidence_text=meas.evidence_text,
                        section=getattr(meas, "section", None),
                        page_number=meas.source_page,
                    )
                    stats["observations"] += 1

            # Refresh persisted RDFTriple log for latest graph build
            session.query(RDFTriple).delete()
            if new_triple_rows:
                session.add_all(new_triple_rows)

        ttl_path = os.path.join(output_dir, "blue_carbon_kg.ttl")
        owl_path = os.path.join(output_dir, "blue_carbon_kg.owl")
        jsonld_path = os.path.join(output_dir, "blue_carbon_kg.jsonld")

        g.serialize(destination=ttl_path, format="turtle")
        g.serialize(destination=owl_path, format="pretty-xml")
        g.serialize(destination=jsonld_path, format="json-ld")

        stats["total_triples"] = len(g)
        stats["instance_triples"] = max(0, len(g) - ontology_triple_count)
        stats["ttl_path"] = ttl_path
        stats["owl_path"] = owl_path
        stats["jsonld_path"] = jsonld_path
        return stats
