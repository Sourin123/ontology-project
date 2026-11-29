"""Entity resolution and canonicalization across Blue Carbon publications."""
import logging
import re
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

CANONICAL_ECOSYSTEMS = {
    "mangrove": "Mangrove",
    "mangrove forest": "Mangrove",
    "mangrove forests": "Mangrove",
    "mangrove ecosystem": "Mangrove",
    "mangrove ecosystems": "Mangrove",
    "seagrass": "SeagrassMeadow",
    "seagrass meadow": "SeagrassMeadow",
    "seagrass meadows": "SeagrassMeadow",
    "seagrass bed": "SeagrassMeadow",
    "seagrass beds": "SeagrassMeadow",
    "salt marsh": "SaltMarsh",
    "salt marshes": "SaltMarsh",
    "saltmarsh": "SaltMarsh",
    "salt_marsh": "SaltMarsh",
    "tidal marsh": "SaltMarsh",
    "coastal wetland": "CoastalWetland",
    "coastal wetlands": "CoastalWetland",
    "cross_ecosystem": "CoastalWetland",
}

CANONICAL_POOLS = {
    "soil organic carbon": "SoilOrganicCarbon",
    "soc": "SoilOrganicCarbon",
    "soil carbon": "SoilOrganicCarbon",
    "sediment organic carbon": "SoilOrganicCarbon",
    "above-ground biomass": "AboveGroundBiomass",
    "aboveground biomass": "AboveGroundBiomass",
    "above ground biomass": "AboveGroundBiomass",
    "agb": "AboveGroundBiomass",
    "below-ground biomass": "BelowGroundBiomass",
    "belowground biomass": "BelowGroundBiomass",
    "below ground biomass": "BelowGroundBiomass",
    "bgb": "BelowGroundBiomass",
    "dead organic matter": "DeadOrganicMatter",
    "dom": "DeadOrganicMatter",
    "litter": "DeadOrganicMatter",
}

CANONICAL_PROCESSES = {
    "carbon sequestration": "CarbonSequestration",
    "sequestration": "CarbonSequestration",
    "carbon storage": "CarbonStorage",
    "carbon stock": "CarbonStorage",
    "carbon burial": "CarbonBurial",
    "carbon accumulation": "CarbonBurial",
    "carbon emission": "CarbonEmission",
    "carbon flux": "CarbonEmission",
}


class EntityResolver:
    """Resolve and deduplicate entity mentions into canonical identifiers."""

    @staticmethod
    def slugify(text: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
        return clean or "unknown"

    def canonical_name(self, text: str, entity_type: str = "") -> str:
        norm = " ".join((text or "").lower().split())
        if entity_type == "Ecosystem" or norm in CANONICAL_ECOSYSTEMS:
            if norm in CANONICAL_ECOSYSTEMS:
                return CANONICAL_ECOSYSTEMS[norm]
        if entity_type == "CarbonPool" or norm in CANONICAL_POOLS:
            if norm in CANONICAL_POOLS:
                return CANONICAL_POOLS[norm]
        if entity_type == "CarbonProcess" or norm in CANONICAL_PROCESSES:
            if norm in CANONICAL_PROCESSES:
                return CANONICAL_PROCESSES[norm]
        if entity_type == "Species":
            parts = norm.split()
            if len(parts) >= 2:
                return f"{parts[0].capitalize()} {parts[1].lower()}"
        return " ".join((text or "").strip().split())

    def resolve(self, entities: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """Group equivalent entity mentions into canonical IDs and labels.

        Returns mapping ``raw_text_lower -> {"canonical_id": str, "canonical_label": str, "entity_type": str}``.
        """
        resolved: Dict[str, Dict[str, Any]] = {}
        for ent in entities:
            raw_text = ent.get("text") or ent.get("entity_text") or ""
            ent_type = ent.get("label") or ent.get("entity_type") or "BlueCarbonEntity"
            if not raw_text.strip():
                continue

            canonical_label = self.canonical_name(raw_text, ent_type)
            canonical_id = f"{self.slugify(ent_type)}_{self.slugify(canonical_label)}"
            resolved[raw_text.lower().strip()] = {
                "canonical_id": canonical_id,
                "canonical_label": canonical_label,
                "entity_type": ent_type,
            }
        return resolved
