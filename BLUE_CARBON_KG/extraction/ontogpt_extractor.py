"""OntoGPT (SPIRES) integration using the custom Blue Carbon LinkML schema."""
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

logger = logging.getLogger(__name__)

DEFAULT_SCHEMA_PATH = str(
    Path(__file__).resolve().parent.parent / "ontology" / "blue_carbon.yaml"
)


class OntoGPTEntity(BaseModel):
    label: str
    category: str
    ontology_id: Optional[str] = None
    evidence: Optional[str] = None


class OntoGPTRelation(BaseModel):
    subject: str
    predicate: str
    object: str
    epistemic_status: str = "explicit"
    evidence: Optional[str] = None


class OntoGPTExtractionResult(BaseModel):
    status: str = "success"
    model: str
    schema_path: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    ecosystems: List[str] = Field(default_factory=list)
    species: List[str] = Field(default_factory=list)
    carbon_pools: List[str] = Field(default_factory=list)
    carbon_processes: List[str] = Field(default_factory=list)
    environmental_factors: List[str] = Field(default_factory=list)
    geographic_locations: List[str] = Field(default_factory=list)
    methods: List[str] = Field(default_factory=list)
    raw_output: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class OntoGPTExtractor:
    """Wrapper around OntoGPT's SPIRESEngine with configurable LLM backend."""

    def __init__(
        self,
        schema_path: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.schema_path = schema_path or DEFAULT_SCHEMA_PATH
        self.model = model or os.getenv("ONTOGPT_MODEL", "gpt-4o-mini")
        self._engine = None

    def is_llm_configured(self) -> bool:
        """Check if an LLM backend is configured via environment variables."""
        if os.getenv("OPENAI_API_KEY"):
            return True
        if os.getenv("ANTHROPIC_API_KEY"):
            return True
        if self.model.startswith("ollama/") or os.getenv("OLLAMA_BASE_URL"):
            return True
        return False

    @staticmethod
    def is_ontogpt_installed() -> bool:
        try:
            import ontogpt  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_engine(self):
        """Instantiate OntoGPT SPIRESEngine with verified installed API."""
        if self._engine is not None:
            return self._engine

        from ontogpt.engines.spires_engine import SPIRESEngine
        from ontogpt.io.template_loader import get_template_details

        if not os.path.exists(self.schema_path):
            raise FileNotFoundError(f"LinkML schema not found: {self.schema_path}")

        template_details = get_template_details(template=self.schema_path)
        self._engine = SPIRESEngine(
            template_details=template_details,
            model=self.model,
        )
        return self._engine

    def extract(self, text: str, max_chars: int = 6000) -> OntoGPTExtractionResult:
        """Run SPIRES ontology-grounded extraction on *text*.

        Skips cleanly without fabricating output when OntoGPT or LLM credentials
        are not configured.
        """
        if not text or not text.strip():
            return OntoGPTExtractionResult(
                status="skipped_empty_text",
                model=self.model,
                schema_path=self.schema_path,
            )

        if not self.is_ontogpt_installed():
            logger.warning("OntoGPT is not installed; skipping SPIRES extraction.")
            return OntoGPTExtractionResult(
                status="skipped_not_installed",
                model=self.model,
                schema_path=self.schema_path,
                error="ontogpt package not installed",
            )

        if not self.is_llm_configured():
            logger.info(
                "No LLM API key (OPENAI_API_KEY / ANTHROPIC_API_KEY) or Ollama backend configured; "
                "skipping OntoGPT LLM call."
            )
            return OntoGPTExtractionResult(
                status="skipped_no_credentials",
                model=self.model,
                schema_path=self.schema_path,
                error="LLM credentials not configured",
            )

        try:
            engine = self._get_engine()
            result = engine.extract_from_text(text[:max_chars])
            payload = self._serialize_extraction(result)
            return OntoGPTExtractionResult(
                status="success",
                model=self.model,
                schema_path=self.schema_path,
                ecosystems=self._collect_labels(payload, "ecosystems"),
                species=self._collect_labels(payload, "species"),
                carbon_pools=self._collect_labels(payload, "carbon_pools"),
                carbon_processes=self._collect_labels(payload, "carbon_processes"),
                environmental_factors=self._collect_labels(payload, "environmental_factors"),
                geographic_locations=self._collect_labels(payload, "geographic_locations"),
                methods=self._collect_labels(payload, "methods"),
                raw_output=payload,
            )
        except Exception as exc:
            logger.error("OntoGPT extraction failed: %s", exc)
            return OntoGPTExtractionResult(
                status="error",
                model=self.model,
                schema_path=self.schema_path,
                error=str(exc),
            )

    def extract_from_file(self, file_path: str) -> OntoGPTExtractionResult:
        """Read text from *file_path* and run OntoGPT extraction."""
        with open(file_path, "r", encoding="utf-8") as f:
            return self.extract(f.read())

    @staticmethod
    def _serialize_extraction(result: Any) -> Dict[str, Any]:
        """Convert OntoGPT ExtractionResult / Pydantic object to a plain dict."""
        if result is None:
            return {}
        if hasattr(result, "model_dump"):
            return result.model_dump()
        if hasattr(result, "dict"):
            return result.dict()
        extracted = getattr(result, "extracted_object", None)
        if extracted is not None:
            if hasattr(extracted, "model_dump"):
                return extracted.model_dump()
            if hasattr(extracted, "dict"):
                return extracted.dict()
            if isinstance(extracted, dict):
                return extracted
        if isinstance(result, dict):
            return result
        return {"raw": str(result)}

    @staticmethod
    def _collect_labels(payload: Dict[str, Any], key: str) -> List[str]:
        obj = payload.get("extracted_object", payload)
        items = obj.get(key) or []
        labels: List[str] = []
        for item in items:
            if isinstance(item, str):
                labels.append(item)
            elif isinstance(item, dict):
                lbl = item.get("label") or item.get("name") or item.get("id")
                if lbl:
                    labels.append(str(lbl))
        return labels
