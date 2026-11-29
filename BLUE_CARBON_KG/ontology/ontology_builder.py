"""Protégé-compatible OWL 2 Blue Carbon Ontology builder using RDFLib & Owlready2."""
import logging
import os
from typing import Dict, List, Optional

from rdflib import BNode, Graph, Literal, Namespace, OWL, RDF, RDFS, URIRef, XSD

logger = logging.getLogger(__name__)

PROV = Namespace("http://www.w3.org/ns/prov#")
SOSA = Namespace("http://www.w3.org/ns/sosa/")
QUDT = Namespace("http://qudt.org/schema/qudt/")
GEO = Namespace("http://www.opengis.net/ont/geosparql#")
DWC = Namespace("http://rs.tdwg.org/dwc/terms/")
DCTERMS = Namespace("http://purl.org/dc/terms/")
SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")
ENVO = Namespace("http://purl.obolibrary.org/obo/ENVO_")


class BlueCarbonOntologyBuilder:
    """Build formal OWL 2 Blue Carbon Ontology serialized to OWL/XML, Turtle, and JSON-LD."""

    def __init__(self, base_iri: str = "http://purl.org/bluecarbon/ontology/") -> None:
        self.base_iri = base_iri if base_iri.endswith(("/", "#")) else base_iri + "/"
        self.bc = Namespace(self.base_iri)
        self.graph = Graph()

    def build(self) -> Graph:
        """Populate RDFLib graph with OWL 2 classes, hierarchy, properties, and selective standard alignments."""
        g = Graph()
        bc = self.bc

        g.bind("bc", bc)
        g.bind("owl", OWL)
        g.bind("rdf", RDF)
        g.bind("rdfs", RDFS)
        g.bind("xsd", XSD)
        g.bind("prov", PROV)
        g.bind("sosa", SOSA)
        g.bind("qudt", QUDT)
        g.bind("geo", GEO)
        g.bind("dwc", DWC)
        g.bind("dcterms", DCTERMS)
        g.bind("skos", SKOS)
        g.bind("envo", ENVO)

        # Ontology header
        ont_uri = URIRef(self.base_iri.rstrip("/"))
        g.add((ont_uri, RDF.type, OWL.Ontology))
        g.add((ont_uri, DCTERMS.title, Literal("Blue Carbon Knowledge Ontology", lang="en")))
        g.add((
            ont_uri,
            DCTERMS.description,
            Literal(
                "Formal OWL 2 ontology for Mangrove, Seagrass, and Salt Marsh Blue Carbon "
                "literature observations, reusing selective PROV-O, SOSA, QUDT, and GeoSPARQL terms.",
                lang="en",
            ),
        ))
        g.add((ont_uri, OWL.versionInfo, Literal("1.0.0")))

        # Selective external class declarations (without importing entire ontologies)
        for ext_cls, ext_label in [
            (PROV.Entity, "PROV Entity"),
            (PROV.Activity, "PROV Activity"),
            (SOSA.Observation, "SOSA Observation"),
            (SOSA.Procedure, "SOSA Procedure"),
            (SOSA.ObservableProperty, "SOSA Observable Property"),
            (QUDT.QuantityValue, "QUDT Quantity Value"),
            (GEO.Feature, "GeoSPARQL Feature"),
        ]:
            g.add((ext_cls, RDF.type, OWL.Class))
            g.add((ext_cls, RDFS.label, Literal(ext_label, lang="en")))

        # Class hierarchy: (name, parent, label, comment, external_alignment)
        classes_spec = [
            ("BlueCarbonEntity", OWL.Thing, "Blue Carbon Entity",
             "Root concept for all domain entities in the Blue Carbon Knowledge Graph.", None),
            ("Ecosystem", "BlueCarbonEntity", "Ecosystem",
             "Coastal vegetated marine ecosystem capable of long-term carbon sequestration.", ENVO["01000254"]),
            ("Mangrove", "Ecosystem", "Mangrove Ecosystem",
             "Intertidal tropical and subtropical coastal forest dominated by halophytic trees.", ENVO["01000181"]),
            ("SeagrassMeadow", "Ecosystem", "Seagrass Meadow",
             "Subtidal or intertidal marine angiosperm meadow.", ENVO["01000053"]),
            ("SaltMarsh", "Ecosystem", "Salt Marsh",
             "Coastal temperate intertidal marsh dominated by salt-tolerant herbaceous plants.", ENVO["01000054"]),
            ("CoastalWetland", "Ecosystem", "Coastal Wetland",
             "General coastal or tidal vegetated wetland ecosystem.", ENVO["00000143"]),
            ("CarbonPool", "BlueCarbonEntity", "Carbon Pool",
             "Physical compartment where carbon is stored within an ecosystem.", None),
            ("AboveGroundBiomass", "CarbonPool", "Above-Ground Biomass Carbon",
             "Carbon stored in living plant biomass above the soil or sediment surface.", None),
            ("BelowGroundBiomass", "CarbonPool", "Below-Ground Biomass Carbon",
             "Carbon stored in living root and rhizome biomass.", None),
            ("DeadOrganicMatter", "CarbonPool", "Dead Organic Matter",
             "Carbon stored in litter, woody debris, and dead roots.", None),
            ("SoilOrganicCarbon", "CarbonPool", "Soil Organic Carbon",
             "Organic carbon stored in marine or coastal wetland soils and sediments.", None),
            ("CarbonProcess", "BlueCarbonEntity", "Carbon Process",
             "Biogeochemical process governing carbon uptake, storage, burial, or loss.", None),
            ("CarbonSequestration", "CarbonProcess", "Carbon Sequestration",
             "Long-term removal and retention of atmospheric CO2 in coastal biomass and soils.", None),
            ("CarbonStorage", "CarbonProcess", "Carbon Storage",
             "Retention of carbon stocks within ecosystem pools over time.", None),
            ("CarbonBurial", "CarbonProcess", "Carbon Burial",
             "Vertical accumulation and preservation of organic carbon in coastal sediments.", None),
            ("CarbonEmission", "CarbonProcess", "Carbon Emission",
             "Release of greenhouse gases (CO2, CH4, N2O) from disturbed or natural coastal wetlands.", None),
            ("EnvironmentalFactor", "BlueCarbonEntity", "Environmental Factor",
             "Abiotic or physical driver affecting blue carbon storage and flux.", None),
            ("Temperature", "EnvironmentalFactor", "Temperature",
             "Water, air, or sediment temperature.", None),
            ("Salinity", "EnvironmentalFactor", "Salinity",
             "Dissolved salt concentration of porewater or overlying water.", None),
            ("SoilPH", "EnvironmentalFactor", "Soil pH",
             "Acidity or alkalinity of wetland soil or sediment.", None),
            ("SedimentCharacteristics", "EnvironmentalFactor", "Sediment Characteristics",
             "Physical and mineralogical traits of coastal sediment.", None),
            ("ScientificObservation", "BlueCarbonEntity", "Scientific Observation",
             "Individual measurement event linking ecosystem, carbon pool/parameter, value, unit, depth, location, method, paper, and evidence.", SOSA.Observation),
            ("Measurement", "BlueCarbonEntity", "Measurement",
             "Quantified value and unit for a scientific observation.", QUDT.QuantityValue),
            ("MeasurementMethod", "BlueCarbonEntity", "Measurement Method",
             "Analytical or field sampling procedure used to obtain an observation.", SOSA.Procedure),
            ("GeographicEntity", "BlueCarbonEntity", "Geographic Entity",
             "Study site, estuary, coastline, or region.", GEO.Feature),
            ("Species", "BlueCarbonEntity", "Species",
             "Biological taxon (plant or associated organism) recorded in a blue carbon study.", None),
            ("ResearchPaper", "BlueCarbonEntity", "Research Paper",
             "Peer-reviewed scientific article or technical report providing literature evidence.", PROV.Entity),
            ("Dataset", "BlueCarbonEntity", "Dataset",
             "Published scientific dataset associated with a blue carbon study.", PROV.Entity),
            ("ConservationActivity", "BlueCarbonEntity", "Conservation Activity",
             "Management, restoration, or blue carbon accounting intervention.", None),
            ("Sediment", "BlueCarbonEntity", "Sediment",
             "Deposited particulate material forming coastal wetland substrate.", None),
            ("SoilProperty", "BlueCarbonEntity", "Soil Property",
             "Measurable physicochemical property of wetland soil (e.g., bulk density, organic matter).", None),
            ("EvidenceSpan", "BlueCarbonEntity", "Evidence Span",
             "Verbatim sentence or span from a publication supporting an assertion.", PROV.Entity),
        ]

        for cls_name, parent, label, comment, ext in classes_spec:
            cls_uri = bc[cls_name]
            parent_uri = parent if isinstance(parent, URIRef) else bc[parent]
            g.add((cls_uri, RDF.type, OWL.Class))
            g.add((cls_uri, RDFS.subClassOf, parent_uri))
            g.add((cls_uri, RDFS.label, Literal(label, lang="en")))
            g.add((cls_uri, RDFS.comment, Literal(comment, lang="en")))
            if ext is not None:
                if str(ext).startswith(str(ENVO)):
                    g.add((cls_uri, SKOS.closeMatch, ext))
                else:
                    g.add((cls_uri, RDFS.subClassOf, ext))

        # Disjointness among core ecosystem subtypes (pairwise owl:disjointWith avoids rdf:List warnings)
        eco_members = [bc.Mangrove, bc.SeagrassMeadow, bc.SaltMarsh]
        for idx, c1 in enumerate(eco_members):
            for c2 in eco_members[idx + 1:]:
                g.add((c1, OWL.disjointWith, c2))

        # Object Properties: (name, domain, range, label, comment, subprop_of)
        obj_props = [
            ("hasCarbonPool", "Ecosystem", "CarbonPool", "has carbon pool",
             "Links an ecosystem to a carbon pool present in it.", None),
            ("hasObservation", "BlueCarbonEntity", "ScientificObservation", "has observation",
             "Links an ecosystem or paper to a scientific observation.", None),
            ("locatedIn", "BlueCarbonEntity", "GeographicEntity", "located in",
             "Associates an ecosystem or observation with a geographic location.", None),
            ("influencedBy", "BlueCarbonEntity", "EnvironmentalFactor", "influenced by",
             "Relates a carbon pool or process to an influencing environmental factor.", None),
            ("measures", "ScientificObservation", "BlueCarbonEntity", "measures",
             "Links an observation to the observed carbon pool or environmental factor.", SOSA.observedProperty),
            ("hasMeasurement", "ScientificObservation", "Measurement", "has measurement",
             "Links a scientific observation to its quantified value and unit.", SOSA.hasResult),
            ("usesMethod", "ScientificObservation", "MeasurementMethod", "uses method",
             "Links an observation to the field or laboratory procedure used.", SOSA.usedProcedure),
            ("reportedIn", "BlueCarbonEntity", "ResearchPaper", "reported in",
             "Links an observation or assertion to the source publication.", PROV.wasDerivedFrom),
            ("concernsEcosystem", "ScientificObservation", "Ecosystem", "concerns ecosystem",
             "Links a scientific observation to the specific ecosystem studied.", SOSA.hasFeatureOfInterest),
            ("hasSpecies", "BlueCarbonEntity", "Species", "has species",
             "Associates an ecosystem or observation with a dominant or studied species.", None),
            ("performsProcess", "Ecosystem", "CarbonProcess", "performs process",
             "Links an ecosystem to a carbon sequestration, storage, burial, or emission process.", None),
            ("containsSediment", "Ecosystem", "Sediment", "contains sediment",
             "Links an ecosystem to sediment types documented in the study.", None),
            ("supportedByEvidence", "BlueCarbonEntity", "EvidenceSpan", "supported by evidence",
             "Links an observation or relation to the verbatim sentence and provenance span.", None),
        ]

        for name, domain, rng, label, comment, super_prop in obj_props:
            prop_uri = bc[name]
            g.add((prop_uri, RDF.type, OWL.ObjectProperty))
            g.add((prop_uri, RDFS.domain, bc[domain]))
            g.add((prop_uri, RDFS.range, bc[rng]))
            g.add((prop_uri, RDFS.label, Literal(label, lang="en")))
            g.add((prop_uri, RDFS.comment, Literal(comment, lang="en")))
            if super_prop is not None:
                g.add((prop_uri, RDFS.subPropertyOf, super_prop))

        # Datatype Properties: (name, domain, xsd_type, label)
        data_props = [
            ("hasValue", "BlueCarbonEntity", XSD.float, "has normalized numeric value"),
            ("hasUnit", "BlueCarbonEntity", XSD.string, "has normalized unit"),
            ("hasRawValue", "BlueCarbonEntity", XSD.string, "has raw reported value"),
            ("hasRawUnit", "BlueCarbonEntity", XSD.string, "has raw reported unit"),
            ("hasParameterType", "ScientificObservation", XSD.string, "has parameter type"),
            ("hasDOI", "ResearchPaper", XSD.string, "has DOI"),
            ("hasTitle", "ResearchPaper", XSD.string, "has title"),
            ("hasLabel", "BlueCarbonEntity", XSD.string, "has label"),
            ("hasYear", "ResearchPaper", XSD.integer, "has publication year"),
            ("hasJournal", "ResearchPaper", XSD.string, "has journal"),
            ("hasConfidence", "BlueCarbonEntity", XSD.float, "has extraction confidence"),
            ("hasSamplingDepth", "ScientificObservation", XSD.string, "has sampling depth"),
            ("hasStudyPeriod", "ScientificObservation", XSD.string, "has study period"),
            ("hasEvidenceText", "BlueCarbonEntity", XSD.string, "has verbatim evidence text"),
            ("hasEpistemicStatus", "BlueCarbonEntity", XSD.string, "has epistemic status"),
            ("hasSection", "BlueCarbonEntity", XSD.string, "has document section"),
            ("hasPageNumber", "BlueCarbonEntity", XSD.integer, "has PDF page number"),
            ("hasScientificName", "Species", XSD.string, "has scientific name"),
            ("isAmbiguous", "ScientificObservation", XSD.boolean, "is ambiguous and needs review"),
        ]

        for name, domain, dtype, label in data_props:
            prop_uri = bc[name]
            g.add((prop_uri, RDF.type, OWL.DatatypeProperty))
            g.add((prop_uri, RDFS.domain, bc[domain]))
            g.add((prop_uri, RDFS.range, dtype))
            g.add((prop_uri, RDFS.label, Literal(label, lang="en")))

        # Annotation properties for Protégé metadata
        for ann in [DCTERMS.title, DCTERMS.description, DCTERMS.source, SKOS.closeMatch]:
            g.add((ann, RDF.type, OWL.AnnotationProperty))

        self.graph = g
        return g

    @staticmethod
    def _add_rdf_list(g: Graph, subject: BNode, predicate: URIRef, items: List[URIRef]) -> None:
        from rdflib.collection import Collection

        list_node = BNode()
        Collection(g, list_node, items)
        g.add((subject, predicate, list_node))

    def save(
        self, output_dir: str, formats: Optional[List[str]] = None
    ) -> Dict[str, str]:
        """Serialize ontology to OWL/XML (.owl), Turtle (.ttl), and JSON-LD (.jsonld)."""
        if len(self.graph) == 0:
            self.build()

        os.makedirs(output_dir, exist_ok=True)
        formats = formats or ["owl", "ttl", "jsonld"]
        saved: Dict[str, str] = {}

        fmt_map = {
            "owl": ("blue_carbon.owl", "pretty-xml"),
            "ttl": ("blue_carbon.ttl", "turtle"),
            "jsonld": ("blue_carbon.jsonld", "json-ld"),
        }

        for fmt in formats:
            if fmt not in fmt_map:
                logger.warning("Unsupported ontology output format: %s", fmt)
                continue
            filename, rdflib_fmt = fmt_map[fmt]
            out_path = os.path.join(output_dir, filename)
            self.graph.serialize(destination=out_path, format=rdflib_fmt)
            saved[fmt] = out_path
            logger.info("Saved ontology (%s) -> %s", fmt, out_path)

        return saved
