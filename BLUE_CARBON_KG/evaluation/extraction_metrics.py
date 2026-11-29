"""Extraction evaluation metrics (NER, relation extraction, and numerical measurements)."""
import logging
from typing import Any, Dict, Iterable, List, Set, Tuple

logger = logging.getLogger(__name__)


class ExtractionMetrics:
    """Compute Precision, Recall, F1, and measurement accuracy against gold annotations."""

    @staticmethod
    def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    def compute_ner_metrics(
        self,
        predictions: List[Dict[str, Any]],
        gold: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        """Entity-level exact/normalized (text, label) Precision, Recall, F1."""
        pred_set: Set[Tuple[str, str]] = {
            (
                str(p.get("text") or p.get("entity_text") or "").strip().lower(),
                str(p.get("label") or p.get("entity_type") or "").strip().lower(),
            )
            for p in predictions
            if (p.get("text") or p.get("entity_text"))
        }
        gold_set: Set[Tuple[str, str]] = {
            (
                str(g.get("text") or g.get("entity_text") or "").strip().lower(),
                str(g.get("label") or g.get("entity_type") or "").strip().lower(),
            )
            for g in gold
            if (g.get("text") or g.get("entity_text"))
        }

        tp = len(pred_set & gold_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        return self._prf(tp, fp, fn)

    def compute_relation_metrics(
        self,
        predictions: List[Dict[str, Any]],
        gold: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        """Triple-level (subject, predicate, object) Precision, Recall, F1."""
        def norm_rel(r: Dict[str, Any]) -> Tuple[str, str, str]:
            return (
                str(r.get("subject_text") or r.get("subject") or "").strip().lower(),
                str(r.get("predicate") or "").strip().lower(),
                str(r.get("object_text") or r.get("object") or "").strip().lower(),
            )

        pred_set = {norm_rel(p) for p in predictions}
        gold_set = {norm_rel(g) for g in gold}
        tp = len(pred_set & gold_set)
        fp = len(pred_set - gold_set)
        fn = len(gold_set - pred_set)
        return self._prf(tp, fp, fn)

    def compute_measurement_metrics(
        self,
        predictions: List[Any],
        gold: List[Dict[str, Any]],
        rel_tol: float = 0.05,
    ) -> Dict[str, float]:
        """Evaluate value accuracy, unit accuracy, and measurement-context accuracy."""
        if not gold:
            return {"value_accuracy": 0.0, "unit_accuracy": 0.0, "context_accuracy": 0.0, "total_gold": 0}

        pred_dicts = [
            p.model_dump() if hasattr(p, "model_dump") else dict(p)
            for p in predictions
        ]

        value_hits = 0
        unit_hits = 0
        context_hits = 0

        for g in gold:
            g_param = str(g.get("parameter_type", "")).lower()
            g_val = g.get("normalized_value")
            g_unit = str(g.get("normalized_unit") or g.get("raw_unit") or "").lower().strip()
            g_eco = str(g.get("ecosystem") or "").lower().strip()

            candidates = [
                p for p in pred_dicts
                if str(p.get("parameter_type", "")).lower() == g_param
            ]

            val_matched = False
            unit_matched = False
            ctx_matched = False

            for p in candidates:
                p_val = p.get("normalized_value")
                if p_val is None:
                    p_val = p.get("value_mean")
                if g_val is not None and p_val is not None:
                    denom = max(abs(float(g_val)), 1e-9)
                    if abs(float(p_val) - float(g_val)) / denom <= rel_tol:
                        val_matched = True
                        p_unit = str(p.get("normalized_unit") or p.get("raw_unit") or "").lower().strip()
                        if p_unit == g_unit:
                            unit_matched = True
                        p_eco = str(p.get("ecosystem") or "").lower().strip()
                        if not g_eco or p_eco == g_eco:
                            ctx_matched = True

            value_hits += int(val_matched)
            unit_hits += int(unit_matched)
            context_hits += int(ctx_matched)

        n = len(gold)
        return {
            "value_accuracy": round(value_hits / n, 4),
            "unit_accuracy": round(unit_hits / n, 4),
            "context_accuracy": round(context_hits / n, 4),
            "total_gold": n,
        }

    def generate_report(self, metrics_dict: Dict[str, Any]) -> str:
        """Format evaluation metrics into a readable text report."""
        lines = ["Blue Carbon Extraction Evaluation Report", "=" * 45]
        for section, values in metrics_dict.items():
            lines.append(f"\n[{section}]")
            if isinstance(values, dict):
                for k, v in values.items():
                    lines.append(f"  {k}: {v}")
            else:
                lines.append(f"  {values}")
        return "\n".join(lines)
