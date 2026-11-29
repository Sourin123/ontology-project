"""Combined GLiNER + rule-based scientific entity extraction pipeline."""
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from extraction.gliner_extractor import GLiNERExtractor

logger = logging.getLogger(__name__)

ECOSYSTEM_SYNONYMS = {
    "mangrove": "Mangrove",
    "mangrove forest": "Mangrove",
    "mangrove forests": "Mangrove",
    "mangrove ecosystem": "Mangrove",
    "seagrass": "SeagrassMeadow",
    "seagrass meadow": "SeagrassMeadow",
    "seagrass meadows": "SeagrassMeadow",
    "seagrass bed": "SeagrassMeadow",
    "salt marsh": "SaltMarsh",
    "salt marshes": "SaltMarsh",
    "saltmarsh": "SaltMarsh",
    "tidal marsh": "SaltMarsh",
    "coastal wetland": "CoastalWetland",
}

CARBON_POOL_TERMS = {
    "soil organic carbon": "SoilOrganicCarbon",
    "soc": "SoilOrganicCarbon",
    "above-ground biomass": "AboveGroundBiomass",
    "aboveground biomass": "AboveGroundBiomass",
    "below-ground biomass": "BelowGroundBiomass",
    "belowground biomass": "BelowGroundBiomass",
    "dead organic matter": "DeadOrganicMatter",
}

CARBON_PROCESS_TERMS = {
    "carbon sequestration": "CarbonSequestration",
    "carbon storage": "CarbonStorage",
    "carbon burial": "CarbonBurial",
    "carbon accumulation": "CarbonBurial",
    "carbon emission": "CarbonEmission",
    "carbon flux": "CarbonEmission",
}

ENV_FACTOR_TERMS = {
    "salinity": "Salinity",
    "temperature": "Temperature",
    "soil ph": "SoilPH",
    "ph": "SoilPH",
    "sediment": "Sediment",
    "hydrology": "EnvironmentalFactor",
    "organic matter": "SoilProperty",
    "bulk density": "SoilProperty",
}

METHOD_TERMS = {
    "sediment core": "SedimentCore",
    "sediment cores": "SedimentCore",
    "soil sampling": "SoilSampling",
    "allometric equation": "AllometricEstimation",
    "allometric equations": "AllometricEstimation",
    "remote sensing": "RemoteSensing",
    "loss on ignition": "LossOnIgnition",
    "elemental analyzer": "ElementalAnalysis",
}

KNOWN_BLUE_CARBON_SPECIES = re.compile(
    r"\b((?:Rhizophora|Avicennia|Bruguiera|Sonneratia|Ceriops|Kandelia|Laguncularia|"
    r"Zostera|Posidonia|Thalassia|Halophila|Halodule|Cymodocea|Enhalus|"
    r"Spartina|Salicornia|Juncus|Phragmites|Sarcocornia)\s+[a-z]{3,})\b"
)


class EntityExtractor:
    """Combines GLiNER neural NER with curated scientific lexicon/regex patterns."""

    def __init__(self, device: str = "auto", use_gliner: bool = True) -> None:
        self.device = device
        self.use_gliner = use_gliner
        self.gliner = GLiNERExtractor(device=device) if use_gliner else None

    def extract_all(
        self,
        text: str,
        section: Optional[str] = None,
        page_number: Optional[int] = None,
        source_doi: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Extract, merge, normalize, and deduplicate domain entities from *text*."""
        if not text or not text.strip():
            return []

        entities: List[Dict[str, Any]] = []
        if self.use_gliner and self.gliner is not None:
            try:
                entities.extend(
                    self.gliner.extract(
                        text,
                        section=section,
                        page_number=page_number,
                        source_doi=source_doi,
                    )
                )
            except Exception as exc:
                logger.warning("GLiNER extraction failed, continuing with rules: %s", exc)

        entities.extend(
            self._extract_rule_based(
                text, section=section, page_number=page_number, source_doi=source_doi
            )
        )

        # Normalize and deduplicate
        merged: List[Dict[str, Any]] = []
        seen = set()
        for ent in entities:
            ent["normalized"] = self.normalize_entity_text(ent["text"], ent["label"])
            key = (ent["text"].lower().strip(), ent["label"], ent.get("start"), ent.get("end"))
            if key in seen:
                continue
            seen.add(key)
            merged.append(ent)

        return merged

    def _extract_rule_based(
        self,
        text: str,
        section: Optional[str],
        page_number: Optional[int],
        source_doi: Optional[str],
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        now_iso = datetime.now(timezone.utc).isoformat()

        term_groups = [
            ("Ecosystem", ECOSYSTEM_SYNONYMS),
            ("CarbonPool", CARBON_POOL_TERMS),
            ("CarbonProcess", CARBON_PROCESS_TERMS),
            ("EnvironmentalFactor", ENV_FACTOR_TERMS),
            ("Method", METHOD_TERMS),
        ]

        for label, lexicon in term_groups:
            for term, canonical in lexicon.items():
                pat = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
                for m in pat.finditer(text):
                    results.append({
                        "text": m.group(0),
                        "label": label,
                        "normalized": canonical,
                        "score": 0.95,
                        "start": m.start(),
                        "end": m.end(),
                        "section": section,
                        "page_number": page_number,
                        "source_doi": source_doi,
                        "evidence_text": GLiNERExtractor._extract_sentence_span(
                            text, m.start(), m.end()
                        ),
                        "model": "rule_lexicon",
                        "timestamp": now_iso,
                        "validation_status": "valid",
                    })

        # Species binomial matcher
        for m in KNOWN_BLUE_CARBON_SPECIES.finditer(text):
            results.append({
                "text": m.group(1),
                "label": "Species",
                "normalized": m.group(1),
                "score": 0.95,
                "start": m.start(),
                "end": m.end(),
                "section": section,
                "page_number": page_number,
                "source_doi": source_doi,
                "evidence_text": GLiNERExtractor._extract_sentence_span(text, m.start(), m.end()),
                "model": "rule_species",
                "timestamp": now_iso,
                "validation_status": "valid",
            })

        return results

    @staticmethod
    def normalize_entity_text(text: str, label: str) -> str:
        key = " ".join(text.lower().split())
        if label == "Ecosystem" and key in ECOSYSTEM_SYNONYMS:
            return ECOSYSTEM_SYNONYMS[key]
        if label == "CarbonPool" and key in CARBON_POOL_TERMS:
            return CARBON_POOL_TERMS[key]
        if label == "CarbonProcess" and key in CARBON_PROCESS_TERMS:
            return CARBON_PROCESS_TERMS[key]
        if label in ("EnvironmentalFactor", "SoilProperty", "Sediment") and key in ENV_FACTOR_TERMS:
            return ENV_FACTOR_TERMS[key]
        if label == "Method" and key in METHOD_TERMS:
            return METHOD_TERMS[key]
        return " ".join(text.strip().split())

    def cleanup(self) -> None:
        """Unload ML models and free GPU memory."""
        if self.gliner is not None:
            self.gliner.unload()
