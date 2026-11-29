"""Evidence-grounded relationship extraction with epistemic status classification."""
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

HYPOTHESIS_CUES = re.compile(
    r"\b(?:hypothesi[sz]e|may|might|could|would|suggests?|potential(?:ly)?|likely|speculate|proposed?)\b",
    re.IGNORECASE,
)
MODEL_INFERRED_CUES = re.compile(
    r"\b(?:model(?:led|ed|ing)?|simulat(?:ed|ion)|predicted|projected|estimated\s+using\s+model)\b",
    re.IGNORECASE,
)
REVIEW_SUMMARY_CUES = re.compile(
    r"\b(?:review|meta-analysis|literature\s+synthesis|previously\s+reported|et\s+al\.)\b",
    re.IGNORECASE,
)
EXPERIMENTAL_CUES = re.compile(
    r"\b(?:we\s+(?:measured|observed|found|sampled|collected|quantified)|in\s+this\s+study|experimental)\b",
    re.IGNORECASE,
)


class RelationExtractor:
    """Extract typed scientific relationships and preserve epistemic status."""

    def extract(
        self,
        text: str,
        entities: List[Dict[str, Any]],
        section: Optional[str] = None,
        page_number: Optional[int] = None,
        source_doi: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Extract candidate relationships from sentences containing co-occurring entities."""
        if not text or not entities:
            return []

        relations: List[Dict[str, Any]] = []
        seen = set()
        now_iso = datetime.now(timezone.utc).isoformat()

        sentences = re.split(r"(?<=[\.\!\?])\s+|\n+", text)
        for sentence in sentences:
            s_clean = sentence.strip()
            if len(s_clean) < 15:
                continue
            s_lower = s_clean.lower()

            sent_entities = [
                e for e in entities
                if e.get("text") and e["text"].lower() in s_lower
            ]
            if len(sent_entities) < 2:
                continue

            epistemic = self.classify_epistemic_status(s_clean)

            # Group entities by schema category
            by_cat: Dict[str, List[Dict[str, Any]]] = {}
            for e in sent_entities:
                by_cat.setdefault(e["label"], []).append(e)

            pairs = self._derive_typed_relations(s_lower, by_cat)
            for subj, pred, obj, conf in pairs:
                key = (subj.lower(), pred, obj.lower(), s_clean)
                if key in seen:
                    continue
                seen.add(key)
                relations.append({
                    "subject_text": subj,
                    "predicate": pred,
                    "object_text": obj,
                    "evidence_text": s_clean,
                    "section": section,
                    "page_number": page_number,
                    "source_doi": source_doi,
                    "confidence": conf,
                    "type": epistemic,
                    "extraction_model": "pattern_based",
                    "timestamp": now_iso,
                    "validation_status": "valid",
                })

        return relations

    @staticmethod
    def classify_epistemic_status(sentence: str) -> str:
        """Distinguish hypotheses, model inferences, review summaries, and experimental findings."""
        if HYPOTHESIS_CUES.search(sentence):
            return "hypothesis"
        if MODEL_INFERRED_CUES.search(sentence):
            return "model_inferred"
        if REVIEW_SUMMARY_CUES.search(sentence):
            return "review_summary"
        if EXPERIMENTAL_CUES.search(sentence):
            return "experimental_finding"
        return "explicit"

    @staticmethod
    def _derive_typed_relations(
        s_lower: str, by_cat: Dict[str, List[Dict[str, Any]]]
    ) -> List[tuple]:
        out = []
        ecosystems = by_cat.get("Ecosystem", [])
        pools = by_cat.get("CarbonPool", [])
        processes = by_cat.get("CarbonProcess", [])
        species = by_cat.get("Species", [])
        locations = by_cat.get("GeographicEntity", [])
        factors = by_cat.get("EnvironmentalFactor", []) + by_cat.get("SoilProperty", [])
        methods = by_cat.get("Method", [])
        sediments = by_cat.get("Sediment", [])

        for eco in ecosystems:
            for pool in pools:
                out.append((eco["text"], "hasCarbonPool", pool["text"], 0.85))
            for proc in processes:
                out.append((eco["text"], "performsProcess", proc["text"], 0.85))
            for sp in species:
                out.append((eco["text"], "hasSpecies", sp["text"], 0.85))
            for loc in locations:
                if any(prep in s_lower for prep in (" in ", " along ", " from ", " of ", " at ")):
                    out.append((eco["text"], "locatedIn", loc["text"], 0.85))
            for sed in sediments:
                out.append((eco["text"], "containsSediment", sed["text"], 0.80))

        for target in pools + processes:
            for fac in factors:
                if any(
                    cue in s_lower
                    for cue in (
                        "influenc", "affect", "driv", "correlat", "varied",
                        "depend", "regulat", "increas", "decreas", "enhanc",
                        "reduc", "control", "promot", "under ",
                    )
                ):
                    out.append((target["text"], "influencedBy", fac["text"], 0.80))
            for meth in methods:
                if any(cue in s_lower for cue in ("using", "measured", "estimated", "collected", "quantified", "by ")):
                    out.append((meth["text"], "measures", target["text"], 0.82))

        return out
