"""Map extracted NLP entities, relationships, and measurements onto OWL ontology concepts."""
import difflib
import logging
from typing import Any, Dict, Optional

from rdflib import Namespace, URIRef

from ontology.entity_resolver import EntityResolver

logger = logging.getLogger(__name__)

BASE_IRI = "http://purl.org/bluecarbon/ontology/"


class OntologyMapper:
    """Maps extracted database/NLP entities, relations, and measurements to Blue Carbon OWL classes/properties."""

    def __init__(self, base_iri: str = BASE_IRI) -> None:
        self.base_iri = base_iri if base_iri.endswith(("/", "#")) else base_iri + "/"
        self.bc = Namespace(self.base_iri)
        self.resolver = EntityResolver()

        self.class_map: Dict[str, str] = {
            "ecosystem": "Ecosystem",
            "mangrove": "Mangrove",
            "seagrass": "SeagrassMeadow",
            "seagrassmeadow": "SeagrassMeadow",
            "saltmarsh": "SaltMarsh",
            "salt_marsh": "SaltMarsh",
            "coastalwetland": "CoastalWetland",
            "coastal_wetland": "CoastalWetland",
            "species": "Species",
            "carbonpool": "CarbonPool",
            "soilorganiccarbon": "SoilOrganicCarbon",
            "abovegroundbiomass": "AboveGroundBiomass",
            "belowgroundbiomass": "BelowGroundBiomass",
            "deadorganicmatter": "DeadOrganicMatter",
            "carbonprocess": "CarbonProcess",
            "carbonsequestration": "CarbonSequestration",
            "carbonstorage": "CarbonStorage",
            "carbonburial": "CarbonBurial",
            "carbonemission": "CarbonEmission",
            "environmentalfactor": "EnvironmentalFactor",
            "temperature": "Temperature",
            "salinity": "Salinity",
            "soilph": "SoilPH",
            "sedimentcharacteristics": "SedimentCharacteristics",
            "geographicentity": "GeographicEntity",
            "geographic_location": "GeographicEntity",
            "method": "MeasurementMethod",
            "measurementmethod": "MeasurementMethod",
            "researchpaper": "ResearchPaper",
            "dataset": "Dataset",
            "conservationactivity": "ConservationActivity",
            "sediment": "Sediment",
            "soilproperty": "SoilProperty",
            "scientificobservation": "ScientificObservation",
            "measurement": "Measurement",
        }

        self.relation_map: Dict[str, str] = {
            "hascarbonpool": "hasCarbonPool",
            "hasobservation": "hasObservation",
            "locatedin": "locatedIn",
            "influencedby": "influencedBy",
            "measures": "measures",
            "usesmethod": "usesMethod",
            "reportedin": "reportedIn",
            "concernsecosystem": "concernsEcosystem",
            "hasspecies": "hasSpecies",
            "performsprocess": "performsProcess",
            "containssediment": "containsSediment",
            "supportedbyevidence": "supportedByEvidence",
        }

        self.measurement_parameter_map: Dict[str, str] = {
            "soil_organic_carbon_stock": "SoilOrganicCarbon",
            "above_ground_biomass_carbon": "AboveGroundBiomass",
            "below_ground_biomass_carbon": "BelowGroundBiomass",
            "carbon_stock": "CarbonPool",
            "carbon_sequestration_rate": "CarbonSequestration",
            "carbon_burial_rate": "CarbonBurial",
            "carbon_emission": "CarbonEmission",
            "carbon_concentration": "SoilOrganicCarbon",
            "carbon_density": "SoilProperty",
            "sampling_depth": "SoilProperty",
            "salinity": "Salinity",
            "temperature": "Temperature",
            "soil_ph": "SoilPH",
        }

    def map_entity(self, entity_dict: Dict[str, Any]) -> URIRef:
        """Map an extracted entity dict to its most specific Blue Carbon OWL class URI."""
        raw_text = entity_dict.get("text") or entity_dict.get("entity_text") or ""
        raw_type = entity_dict.get("label") or entity_dict.get("entity_type") or ""

        canonical = self.resolver.canonical_name(raw_text, raw_type)
        cand_key = canonical.lower().replace("_", "").replace(" ", "")
        if cand_key in self.class_map:
            return self.bc[self.class_map[cand_key]]

        type_key = raw_type.lower().replace("_", "").replace(" ", "")
        if type_key in self.class_map:
            return self.bc[self.class_map[type_key]]

        # Fuzzy fallback on class keys
        matches = difflib.get_close_matches(type_key or cand_key, list(self.class_map.keys()), n=1, cutoff=0.75)
        if matches:
            return self.bc[self.class_map[matches[0]]]

        return self.bc.BlueCarbonEntity

    def map_relation(self, relation_dict: Dict[str, Any]) -> Optional[URIRef]:
        """Map a relation predicate string to a Blue Carbon OWL ObjectProperty URI."""
        pred = (relation_dict.get("predicate") or "").strip().lower().replace("_", "")
        if pred in self.relation_map:
            return self.bc[self.relation_map[pred]]

        matches = difflib.get_close_matches(pred, list(self.relation_map.keys()), n=1, cutoff=0.8)
        if matches:
            return self.bc[self.relation_map[matches[0]]]
        return None

    def map_measurement(self, measurement_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Map a measurement record to observation target parameter class and ecosystem class."""
        param = (measurement_dict.get("parameter_type") or "").lower()
        target_cls = self.measurement_parameter_map.get(param, "BlueCarbonEntity")

        eco_raw = (measurement_dict.get("ecosystem") or "").lower().replace("_", "").replace(" ", "")
        eco_cls = self.class_map.get(eco_raw, "Ecosystem") if eco_raw else None

        return {
            "observation_class": self.bc.ScientificObservation,
            "measurement_class": self.bc.Measurement,
            "parameter_class": self.bc[target_cls],
            "ecosystem_class": self.bc[eco_cls] if eco_cls else None,
        }
