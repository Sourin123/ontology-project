"""Structured Pydantic validation and evidence auditing for extracted knowledge."""
import logging
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


class ValidatedEntitySchema(BaseModel):
    text: str = Field(min_length=1)
    label: str = Field(min_length=1)
    evidence_text: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Entity text cannot be blank")
        return v.strip()


class ValidatedRelationSchema(BaseModel):
    subject_text: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object_text: str = Field(min_length=1)
    evidence_text: str = Field(min_length=5)
    type: str = Field(default="explicit")

    @field_validator("type")
    @classmethod
    def valid_epistemic_type(cls, v: str) -> str:
        allowed = {
            "explicit", "experimental_finding", "review_summary",
            "model_inferred", "hypothesis", "inferred", "hypothetical",
        }
        if v not in allowed:
            raise ValueError(f"Unsupported relation type: {v}")
        return v


class EvidenceValidator:
    """Validate extracted entities, relations, and measurements before KG ingestion."""

    def validate_entity(self, entity: Dict[str, Any]) -> Dict[str, Any]:
        errors: List[str] = []
        warnings: List[str] = []
        try:
            ValidatedEntitySchema(**entity)
        except Exception as exc:
            errors.append(str(exc))

        if not entity.get("evidence_text"):
            warnings.append("Missing sentence evidence_text")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    def validate_relation(self, relation: Dict[str, Any]) -> Dict[str, Any]:
        errors: List[str] = []
        warnings: List[str] = []
        try:
            ValidatedRelationSchema(**relation)
        except Exception as exc:
            errors.append(str(exc))

        if relation.get("subject_text", "").lower() == relation.get("object_text", "").lower():
            errors.append("Self-referential relation rejected")

        if relation.get("type") in ("hypothesis", "hypothetical", "model_inferred"):
            warnings.append(f"Non-factual epistemic status: {relation.get('type')}")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    def validate_measurement(self, measurement: Any) -> Dict[str, Any]:
        errors: List[str] = []
        warnings: List[str] = []
        data = measurement.model_dump() if hasattr(measurement, "model_dump") else dict(measurement)

        if not data.get("parameter_type"):
            errors.append("Missing parameter_type")
        if not data.get("raw_value"):
            errors.append("Missing raw_value")
        if not data.get("evidence_text"):
            errors.append("Missing evidence_text")

        has_numeric = any(
            data.get(k) is not None
            for k in ("normalized_value", "value_mean", "value_min", "value_max")
        )
        if not has_numeric:
            try:
                float(str(data.get("raw_value", "")).split()[0])
            except Exception:
                errors.append(f"Non-numeric raw_value: {data.get('raw_value')}")

        if data.get("ambiguous"):
            warnings.append("Ambiguous unit or context; flagged for review")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    def validate_extraction_batch(
        self,
        entities: List[Dict[str, Any]],
        relations: List[Dict[str, Any]],
        measurements: List[Any],
    ) -> Dict[str, Any]:
        """Validate a batch of extracted records and summarize counts."""
        report = {
            "entities": {"valid": 0, "invalid": 0, "warnings": 0},
            "relations": {"valid": 0, "invalid": 0, "warnings": 0},
            "measurements": {"valid": 0, "invalid": 0, "warnings": 0},
            "errors": [],
        }

        for ent in entities:
            res = self.validate_entity(ent)
            if res["valid"]:
                report["entities"]["valid"] += 1
            else:
                report["entities"]["invalid"] += 1
                report["errors"].extend(res["errors"])
            if res["warnings"]:
                report["entities"]["warnings"] += 1

        for rel in relations:
            res = self.validate_relation(rel)
            if res["valid"]:
                report["relations"]["valid"] += 1
            else:
                report["relations"]["invalid"] += 1
                report["errors"].extend(res["errors"])
            if res["warnings"]:
                report["relations"]["warnings"] += 1

        for meas in measurements:
            res = self.validate_measurement(meas)
            if res["valid"]:
                report["measurements"]["valid"] += 1
            else:
                report["measurements"]["invalid"] += 1
                report["errors"].extend(res["errors"])
            if res["warnings"]:
                report["measurements"]["warnings"] += 1

        return report
