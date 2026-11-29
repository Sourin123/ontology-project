"""PROV-O provenance graph helpers for literature-derived assertions."""
import hashlib
import logging
from datetime import datetime, timezone
from typing import Optional

from rdflib import Graph, Literal, Namespace, RDF, URIRef, XSD

logger = logging.getLogger(__name__)

PROV = Namespace("http://www.w3.org/ns/prov#")
DCTERMS = Namespace("http://purl.org/dc/terms/")


class ProvenanceGenerator:
    """Attach PROV-O provenance metadata to RDF entities and observations."""

    def __init__(self, kg_base_iri: str = "http://purl.org/bluecarbon/kg/", bc_base_iri: str = "http://purl.org/bluecarbon/ontology/") -> None:
        self.kg_base = kg_base_iri if kg_base_iri.endswith(("/", "#")) else kg_base_iri + "/"
        self.bc_base = bc_base_iri if bc_base_iri.endswith(("/", "#")) else bc_base_iri + "/"
        self.kg = Namespace(self.kg_base)
        self.bc = Namespace(self.bc_base)

    def add_extraction_provenance(
        self,
        graph: Graph,
        entity_uri: URIRef,
        paper_uri: Optional[URIRef] = None,
        source_doi: Optional[str] = None,
        model: Optional[str] = None,
        timestamp: Optional[str] = None,
        evidence_text: Optional[str] = None,
        section: Optional[str] = None,
        page_number: Optional[int] = None,
    ) -> URIRef:
        """Create a prov:Activity and prov:Entity evidence link for an extracted assertion."""
        graph.bind("prov", PROV)
        graph.bind("dcterms", DCTERMS)

        ts = timestamp or datetime.now(timezone.utc).isoformat()
        digest = hashlib.md5(f"{entity_uri}|{model}|{ts}".encode("utf-8")).hexdigest()[:12]
        activity_uri = self.kg[f"activity_{digest}"]
        agent_uri = self.kg[f"agent_{self._slug(model or 'pipeline')}"]

        graph.add((entity_uri, RDF.type, PROV.Entity))
        graph.add((activity_uri, RDF.type, PROV.Activity))
        graph.add((agent_uri, RDF.type, PROV.SoftwareAgent))
        graph.add((agent_uri, DCTERMS.title, Literal(model or "BlueCarbonKG")))

        graph.add((entity_uri, PROV.wasGeneratedBy, activity_uri))
        graph.add((activity_uri, PROV.wasAssociatedWith, agent_uri))
        graph.add((entity_uri, PROV.generatedAtTime, Literal(ts, datatype=XSD.dateTime)))

        if paper_uri is not None:
            graph.add((entity_uri, PROV.wasDerivedFrom, paper_uri))
            graph.add((entity_uri, self.bc.reportedIn, paper_uri))
            graph.add((activity_uri, PROV.used, paper_uri))

        if source_doi:
            graph.add((entity_uri, DCTERMS.source, Literal(source_doi)))

        if evidence_text:
            ev_digest = hashlib.md5(evidence_text.encode("utf-8")).hexdigest()[:12]
            ev_uri = self.kg[f"evidence_{ev_digest}"]
            graph.add((ev_uri, RDF.type, self.bc.EvidenceSpan))
            graph.add((ev_uri, RDF.type, PROV.Entity))
            graph.add((ev_uri, self.bc.hasEvidenceText, Literal(evidence_text)))
            if section:
                graph.add((ev_uri, self.bc.hasSection, Literal(section)))
            if page_number is not None:
                graph.add((ev_uri, self.bc.hasPageNumber, Literal(int(page_number), datatype=XSD.integer)))
            if paper_uri is not None:
                graph.add((ev_uri, PROV.wasDerivedFrom, paper_uri))
            graph.add((entity_uri, self.bc.supportedByEvidence, ev_uri))

        return activity_uri

    @staticmethod
    def _slug(val: str) -> str:
        return "".join(ch if ch.isalnum() else "_" for ch in val.lower()).strip("_") or "agent"
