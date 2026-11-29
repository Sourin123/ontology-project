"""Scientific numerical measurement extraction and Pint unit normalization."""
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import pint
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Build domain-aware Pint UnitRegistry
ureg = pint.UnitRegistry()
ureg.define("percent = 0.01 * dimensionless = %")
ureg.define("PSU = 1 * dimensionless = psu = ppt")
ureg.define("permille = 0.001 * dimensionless = ‰")
ureg.define("year = 365.25 * day = yr = y")
ureg.define("hectare = 10000 * meter ** 2 = ha")
ureg.define("tonne = 1000 * kilogram = t = Mg")


class MeasurementRecord(BaseModel):
    """Validated scientific measurement extracted from literature."""

    parameter_type: str
    raw_value: str
    raw_unit: str
    normalized_value: Optional[float] = None
    normalized_unit: Optional[str] = None
    value_min: Optional[float] = None
    value_max: Optional[float] = None
    value_mean: Optional[float] = None
    value_std: Optional[float] = None
    ecosystem: Optional[str] = None
    species: Optional[str] = None
    geographic_location: Optional[str] = None
    sampling_depth: Optional[str] = None
    measurement_method: Optional[str] = None
    study_period: Optional[str] = None
    source_page: Optional[int] = None
    section: Optional[str] = None
    evidence_text: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    ambiguous: bool = False
    validation_status: str = "valid"


# Shared numeric expression: handles mean±std, ranges (to / - / –), or single floats
NUM_PATTERN = (
    r"(?P<val1>\d+(?:\.\d+)?)"
    r"(?:\s*(?:±|\+/-)\s*(?P<std>\d+(?:\.\d+)?)"
    r"|\s*(?:to|–|-)\s*(?P<val2>\d+(?:\.\d+)?))?"
)

UNIT_CONVERSION_MAP: Dict[str, Tuple[str, str]] = {
    # Carbon stock -> Mg C / ha
    "mg c ha-1": ("megagram / hectare", "Mg C ha-1"),
    "mg c/ha": ("megagram / hectare", "Mg C ha-1"),
    "t c ha-1": ("megagram / hectare", "Mg C ha-1"),
    "tc ha-1": ("megagram / hectare", "Mg C ha-1"),
    "t c/ha": ("megagram / hectare", "Mg C ha-1"),
    "mg/ha": ("megagram / hectare", "Mg ha-1"),
    "t/ha": ("megagram / hectare", "Mg ha-1"),
    "g c m-2": ("gram / meter ** 2", "Mg C ha-1"),
    "g c/m2": ("gram / meter ** 2", "Mg C ha-1"),
    "kg c m-2": ("kilogram / meter ** 2", "Mg C ha-1"),
    "kg c/m2": ("kilogram / meter ** 2", "Mg C ha-1"),
    "kg m-2": ("kilogram / meter ** 2", "Mg ha-1"),
    # Carbon sequestration / burial rate -> Mg C / ha / yr
    "mg c ha-1 yr-1": ("megagram / hectare / year", "Mg C ha-1 yr-1"),
    "mg c ha-1 y-1": ("megagram / hectare / year", "Mg C ha-1 yr-1"),
    "t c ha-1 yr-1": ("megagram / hectare / year", "Mg C ha-1 yr-1"),
    "g c m-2 yr-1": ("gram / meter ** 2 / year", "Mg C ha-1 yr-1"),
    "g c m-2 y-1": ("gram / meter ** 2 / year", "Mg C ha-1 yr-1"),
    "g c/m2/yr": ("gram / meter ** 2 / year", "Mg C ha-1 yr-1"),
    "kg c m-2 yr-1": ("kilogram / meter ** 2 / year", "Mg C ha-1 yr-1"),
    # Carbon concentration -> %
    "%": ("percent", "%"),
    "g kg-1": ("gram / kilogram", "%"),
    "g/kg": ("gram / kilogram", "%"),
    "mg g-1": ("milligram / gram", "%"),
    # Bulk / carbon density -> g / cm**3
    "g cm-3": ("gram / centimeter ** 3", "g cm-3"),
    "g/cm3": ("gram / centimeter ** 3", "g cm-3"),
    "g c cm-3": ("gram / centimeter ** 3", "g C cm-3"),
    "kg m-3": ("kilogram / meter ** 3", "g cm-3"),
    # Depth -> cm
    "cm": ("centimeter", "cm"),
    "m": ("meter", "cm"),
    "mm": ("millimeter", "cm"),
    # Salinity -> PSU
    "psu": ("PSU", "PSU"),
    "ppt": ("PSU", "PSU"),
    "‰": ("PSU", "PSU"),
    # Temperature -> degC
    "°c": ("degC", "degC"),
    "c": ("degC", "degC"),
}

TARGET_PINT_UNIT: Dict[str, str] = {
    "Mg C ha-1": "megagram / hectare",
    "Mg ha-1": "megagram / hectare",
    "Mg C ha-1 yr-1": "megagram / hectare / year",
    "%": "percent",
    "g cm-3": "gram / centimeter ** 3",
    "g C cm-3": "gram / centimeter ** 3",
    "cm": "centimeter",
    "PSU": "PSU",
    "degC": "degC",
}

ECOSYSTEM_KEYWORDS = {
    "mangrove": "mangrove",
    "seagrass": "seagrass",
    "salt marsh": "salt_marsh",
    "saltmarsh": "salt_marsh",
    "tidal marsh": "salt_marsh",
    "coastal wetland": "coastal_wetland",
}

METHOD_PATTERNS = [
    "sediment core", "soil core", "allometric equation", "loss on ignition",
    "elemental analyzer", "dry combustion", "walkley-black", "210pb", "137cs",
    "eddy covariance", "remote sensing", "chamber method", "chns analyzer",
]

DEPTH_CONTEXT_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:–|-|to)\s*\d+(?:\.\d+)?\s*(?:cm|m)|(?:top|depth\s+of)\s+\d+(?:\.\d+)?\s*(?:cm|m))",
    re.IGNORECASE,
)

SPECIES_CONTEXT_RE = re.compile(
    r"\b([A-Z][a-z]{2,}\s+[a-z]{3,})\b"
)


class MeasurementExtractor:
    """Extract and normalize numerical blue carbon measurements with Pint and evidence provenance."""

    # Ordered patterns: specific rate/stock/flux patterns before generic depth/env
    PATTERNS: List[Tuple[str, re.Pattern]] = [
        (
            "carbon_sequestration_rate",
            re.compile(
                rf"{NUM_PATTERN}\s*(?P<unit>(?:Mg|t|kg|g)\s*C?\s*(?:ha|m)\s*(?:⁻[¹²]|[-−]?[12]|/ha|/m2)?\s*(?:yr|y|year)\s*(?:⁻¹|[-−]?1|/yr)?)",
                re.IGNORECASE,
            ),
        ),
        (
            "carbon_stock",
            re.compile(
                rf"{NUM_PATTERN}\s*(?P<unit>(?:Mg|t|kg|g)\s*C?\s*(?:/\s*(?:ha|m[²2])|\s*(?:ha|m)\s*(?:⁻[¹²]|[-−]?[12])))",
                re.IGNORECASE,
            ),
        ),
        (
            "carbon_density",
            re.compile(
                rf"{NUM_PATTERN}\s*(?P<unit>(?:g|mg|kg)\s*C?\s*(?:/\s*(?:cm[³3]|m[³3])|\s*(?:cm|m)\s*(?:⁻³|[-−]?3)))",
                re.IGNORECASE,
            ),
        ),
        (
            "carbon_emission",
            re.compile(
                rf"(?:CO2|CH4|N2O|emission|efflux|flux)[^.\n]{{0,45}}?{NUM_PATTERN}\s*(?P<unit>(?:µmol|mmol|mg|g|Mg)\s*(?:CO2e?|CH4|C)?\s*m\s*(?:⁻²|[-−]?2)\s*(?:s|h|d|yr)\s*(?:⁻¹|[-−]?1))",
                re.IGNORECASE,
            ),
        ),
        (
            "carbon_concentration",
            re.compile(
                rf"(?:organic\s+carbon|SOC|C\s*org|carbon\s+(?:content|concentration))[^.\n]{{0,35}}?{NUM_PATTERN}\s*(?P<unit>%|g\s*kg(?:⁻¹|[-−]?1)|g/kg|mg\s*g(?:⁻¹|[-−]?1))",
                re.IGNORECASE,
            ),
        ),
        (
            "sampling_depth",
            re.compile(
                rf"(?:depth(?:s)?\s+(?:of|from|up\s+to)?|top|core(?:s)?\s+(?:of|to)?)\s*{NUM_PATTERN}\s*(?P<unit>cm|m)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "salinity",
            re.compile(
                rf"(?:salinity[^.\n]{{0,30}}?)?{NUM_PATTERN}\s*(?P<unit>PSU|ppt|‰)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "temperature",
            re.compile(
                rf"{NUM_PATTERN}\s*(?P<unit>°\s*C)\b",
                re.IGNORECASE,
            ),
        ),
        (
            "soil_ph",
            re.compile(
                rf"\bpH\b(?:\s+(?:ranged\s+from|was|of|averaged|between))?\s*{NUM_PATTERN}",
                re.IGNORECASE,
            ),
        ),
    ]

    def extract(
        self,
        text: str,
        source_info: Optional[Dict[str, Any]] = None,
    ) -> List[MeasurementRecord]:
        """Extract all validated measurements from *text* preserving evidence."""
        if not text or not text.strip():
            return []

        source_info = source_info or {}
        records: List[MeasurementRecord] = []
        seen_spans = set()

        for sentence in self._split_sentences(text):
            for base_param, pattern in self.PATTERNS:
                for match in pattern.finditer(sentence):
                    span_key = (sentence, match.start(), match.end())
                    if any(
                        s == sentence and not (match.end() <= a or match.start() >= b)
                        for s, a, b in seen_spans
                    ):
                        continue
                    seen_spans.add(span_key)

                    record = self._build_record(base_param, match, sentence, source_info)
                    if record is not None:
                        records.append(record)

        return records

    def _build_record(
        self,
        base_param: str,
        match: re.Match,
        sentence: str,
        source_info: Dict[str, Any],
    ) -> Optional[MeasurementRecord]:
        groups = match.groupdict()
        val1_str = groups.get("val1")
        if not val1_str:
            return None

        val1 = float(val1_str)
        val2_str = groups.get("val2")
        std_str = groups.get("std")
        raw_unit = (groups.get("unit") or ("pH" if base_param == "soil_ph" else "")).strip()

        # Refine parameter type based on local sentence context without guessing across sentences
        param_type = self._refine_parameter_type(base_param, sentence)

        # Numeric breakdown
        value_mean = None
        value_std = None
        value_min = None
        value_max = None
        numeric_for_conversion = val1

        if std_str is not None:
            value_mean = val1
            value_std = float(std_str)
            raw_value = f"{val1_str} ± {std_str}"
        elif val2_str is not None:
            val2 = float(val2_str)
            value_min = min(val1, val2)
            value_max = max(val1, val2)
            numeric_for_conversion = (value_min + value_max) / 2.0
            raw_value = f"{val1_str}-{val2_str}"
        else:
            raw_value = val1_str

        # Convert unit safely with Pint
        norm_val, norm_unit, ambiguous = self.normalize_unit(
            numeric_for_conversion, raw_unit, param_type
        )

        # Extract strictly local context from sentence
        lower_sent = sentence.lower()
        ecosystem = source_info.get("ecosystem")
        for kw, eco in ECOSYSTEM_KEYWORDS.items():
            if kw in lower_sent:
                ecosystem = eco
                break

        method = next((m for m in METHOD_PATTERNS if m in lower_sent), None)
        depth_match = DEPTH_CONTEXT_RE.search(sentence)
        sampling_depth = depth_match.group(1) if depth_match and param_type != "sampling_depth" else None

        species = None
        sp_match = SPECIES_CONTEXT_RE.search(sentence)
        if sp_match and sp_match.group(1).split()[0].lower() not in {"soil", "carbon", "above", "below", "salinity", "temperature", "these", "this"}:
            species = sp_match.group(1)

        validation_status = "needs_review" if ambiguous else "valid"
        confidence = 0.7 if ambiguous else 0.9

        return MeasurementRecord(
            parameter_type=param_type,
            raw_value=raw_value,
            raw_unit=raw_unit or "dimensionless",
            normalized_value=norm_val,
            normalized_unit=norm_unit,
            value_min=value_min,
            value_max=value_max,
            value_mean=value_mean,
            value_std=value_std,
            ecosystem=ecosystem,
            species=species,
            sampling_depth=sampling_depth,
            measurement_method=method,
            source_page=source_info.get("page"),
            section=source_info.get("section"),
            evidence_text=sentence.strip(),
            confidence=confidence,
            ambiguous=ambiguous,
            validation_status=validation_status,
        )

    @staticmethod
    def _refine_parameter_type(base_param: str, sentence: str) -> str:
        s = sentence.lower()
        if base_param == "carbon_stock":
            if "above-ground" in s or "aboveground" in s or "agb" in s:
                return "above_ground_biomass_carbon"
            if "below-ground" in s or "belowground" in s or "bgb" in s or "root biomass" in s:
                return "below_ground_biomass_carbon"
            if "soil" in s or "sediment" in s or "soc" in s:
                return "soil_organic_carbon_stock"
            return "carbon_stock"
        if base_param == "carbon_sequestration_rate":
            if "burial" in s:
                return "carbon_burial_rate"
            if "emission" in s or "efflux" in s or "flux" in s:
                return "carbon_emission"
            return "carbon_sequestration_rate"
        return base_param

    @staticmethod
    def _clean_unit_key(raw_unit: str) -> str:
        u = raw_unit.lower().strip()
        u = (
            u.replace("⁻¹", "-1")
            .replace("⁻²", "-2")
            .replace("⁻³", "-3")
            .replace("−1", "-1")
            .replace("−2", "-2")
            .replace("−3", "-3")
            .replace("²", "2")
            .replace("³", "3")
        )
        u = re.sub(r"\s+", " ", u)
        u = re.sub(r"\s*/\s*", "/", u)
        return u

    def normalize_unit(
        self, value: float, raw_unit: str, param_type: str
    ) -> Tuple[Optional[float], Optional[str], bool]:
        """Convert *value* in *raw_unit* to canonical unit via Pint.

        Returns ``(normalized_value, normalized_unit, ambiguous)``.
        """
        if param_type == "soil_ph":
            if 0.0 <= value <= 14.0:
                return round(value, 4), "pH", False
            return None, None, True

        key = self._clean_unit_key(raw_unit)
        mapping = UNIT_CONVERSION_MAP.get(key)
        if not mapping:
            return None, None, True

        src_pint_expr, canonical_label = mapping
        # Distinguish dry biomass Mg/ha vs carbon stock Mg C/ha when 'C' is omitted
        ambiguous = key in {"mg/ha", "t/ha", "kg m-2"} and "carbon" in param_type

        target_pint_expr = TARGET_PINT_UNIT.get(canonical_label)
        if not target_pint_expr:
            return round(value, 4), canonical_label, ambiguous

        try:
            qty = ureg.Quantity(value, src_pint_expr)
            converted = qty.to(target_pint_expr)
            return round(float(converted.magnitude), 6), canonical_label, ambiguous
        except Exception as exc:
            logger.debug("Pint conversion failed for %s %s: %s", value, raw_unit, exc)
            return None, None, True

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        parts = re.split(r"(?<=[\.\!\?])\s+(?=[A-Z0-9])|\n+", text)
        return [p.strip() for p in parts if p and len(p.strip()) >= 5]
