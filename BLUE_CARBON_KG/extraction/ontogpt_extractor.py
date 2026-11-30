"""OntoGPT (SPIRES) integration using the custom Blue Carbon LinkML schema.

Supports:
- OpenRouter (`OPENROUTER_API_KEY`, `openrouter/...` models)
- OpenCode Zen (`OPENCODE_API_KEY`, `OPENCODE_API_BASE=https://opencode.ai/zen/v1`, `opencode/...` models)
- OpenAI (`OPENAI_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`), and local Ollama (`OLLAMA_BASE_URL`)
"""
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

logger = logging.getLogger(__name__)

DEFAULT_SCHEMA_PATH = str(
    Path(__file__).resolve().parent.parent / "ontology" / "blue_carbon.yaml"
)
DEFAULT_OPENCODE_BASE = "https://opencode.ai/zen/v1"
DEFAULT_OPENCODE_MODEL = "big-pickle"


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
    """Wrapper around OntoGPT's SPIRESEngine supporting OpenRouter, OpenCode, OpenAI, Anthropic, and Ollama."""

    def __init__(
        self,
        schema_path: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.schema_path = schema_path or DEFAULT_SCHEMA_PATH
        raw_model = os.getenv("ONTOGPT_MODEL") or model or "gpt-4o-mini"
        self.provider, self.model, self.api_base = self._resolve_provider_and_model(raw_model)
        self._engine = None

    @staticmethod
    def _is_placeholder(val: Optional[str]) -> bool:
        if not val:
            return True
        v = val.strip().lower()
        return not v or v.startswith("your-") or v.endswith("-here")

    @classmethod
    def _get_env_key(cls, env_var: str) -> str:
        val = os.getenv(env_var, "").strip()
        return "" if cls._is_placeholder(val) else val

    @classmethod
    def _get_openrouter_key(cls) -> str:
        key = cls._get_env_key("OPENROUTER_API_KEY")
        if key:
            return key
        # Backward compatibility: detect OpenRouter keys placed in OPENAI_API_KEY
        openai_val = cls._get_env_key("OPENAI_API_KEY")
        if openai_val.startswith("sk-or-"):
            return openai_val
        return ""

    @classmethod
    def _get_openai_key(cls) -> str:
        openai_val = cls._get_env_key("OPENAI_API_KEY")
        if openai_val and not openai_val.startswith("sk-or-"):
            return openai_val
        return ""

    @classmethod
    def _get_opencode_key(cls) -> str:
        return cls._get_env_key("OPENCODE_API_KEY")

    @classmethod
    def _resolve_provider_and_model(cls, raw_model: str) -> Tuple[str, str, Optional[str]]:
        """Resolve (provider, litellm_model, api_base) from env vars and model name."""
        explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        opencode_base = os.getenv("OPENCODE_API_BASE", "").strip() or DEFAULT_OPENCODE_BASE

        if explicit_provider == "opencode" or raw_model.startswith("opencode/"):
            clean = raw_model[len("opencode/"):] if raw_model.startswith("opencode/") else raw_model
            if clean.lower() in ("bigpickle", "big_pickle"):
                clean = "big-pickle"
            if clean in ("gpt-4o-mini", ""):
                clean = os.getenv("OPENCODE_MODEL", "").strip() or DEFAULT_OPENCODE_MODEL
            return "opencode", clean, opencode_base

        if explicit_provider == "openrouter" or raw_model.startswith("openrouter/"):
            if raw_model.startswith("openrouter/"):
                return "openrouter", raw_model, None
            return "openrouter", (f"openrouter/{raw_model}" if "/" in raw_model else f"openrouter/openai/{raw_model}"), None

        if raw_model.startswith("ollama/") or explicit_provider == "ollama":
            m = raw_model if raw_model.startswith("ollama/") else f"ollama/{raw_model}"
            return "ollama", m, os.getenv("OLLAMA_BASE_URL", "").strip() or None

        if raw_model.startswith("anthropic/") or explicit_provider == "anthropic":
            return "anthropic", raw_model, None

        # Auto-detect from configured credentials
        if cls._get_openrouter_key():
            m = raw_model if raw_model.startswith("openrouter/") else (
                f"openrouter/{raw_model}" if "/" in raw_model else f"openrouter/openai/{raw_model}"
            )
            return "openrouter", m, None

        if cls._get_opencode_key():
            clean = os.getenv("OPENCODE_MODEL", "").strip() or (
                DEFAULT_OPENCODE_MODEL if raw_model == "gpt-4o-mini" else raw_model
            )
            return "opencode", clean, opencode_base

        if cls._get_openai_key():
            return "openai", raw_model, None

        if cls._get_env_key("ANTHROPIC_API_KEY"):
            return "anthropic", raw_model, None

        if not cls._is_placeholder(os.getenv("OLLAMA_BASE_URL")):
            m = raw_model if raw_model.startswith("ollama/") else f"ollama/{raw_model}"
            return "ollama", m, os.getenv("OLLAMA_BASE_URL", "").strip()

        return "unconfigured", raw_model, None

    def is_llm_configured(self) -> bool:
        """Check if any supported LLM credential or local Ollama backend is configured."""
        return bool(
            self._get_openrouter_key()
            or self._get_opencode_key()
            or self._get_openai_key()
            or self._get_env_key("ANTHROPIC_API_KEY")
            or self.model.startswith("ollama/")
            or not self._is_placeholder(os.getenv("OLLAMA_BASE_URL"))
        )

    def _active_api_key(self) -> str:
        if self.provider == "openrouter":
            return self._get_openrouter_key()
        if self.provider == "opencode":
            return self._get_opencode_key()
        if self.provider == "openai":
            return self._get_openai_key()
        if self.provider == "anthropic":
            return self._get_env_key("ANTHROPIC_API_KEY")
        return ""

    @staticmethod
    def is_ontogpt_installed() -> bool:
        try:
            import ontogpt  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_engine(self):
        """Instantiate OntoGPT SPIRESEngine with explicit LLMClient credentials."""
        if self._engine is not None:
            return self._engine

        raw_model = os.getenv("ONTOGPT_MODEL") or self.model
        self.provider, self.model, self.api_base = self._resolve_provider_and_model(raw_model)

        from litellm.caching.caching import LiteLLMCacheType
        if not hasattr(LiteLLMCacheType, "DISK") and hasattr(LiteLLMCacheType, "LOCAL"):
            # ontogpt 1.2.0 references LiteLLMCacheType.DISK removed in litellm >= 1.111
            setattr(LiteLLMCacheType, "DISK", LiteLLMCacheType.LOCAL)

        from ontogpt.clients.llm_client import LLMClient
        from ontogpt.engines.spires_engine import SPIRESEngine
        from ontogpt.io.template_loader import get_template_details

        if not os.path.exists(self.schema_path):
            raise FileNotFoundError(f"LinkML schema not found: {self.schema_path}")

        api_key = self._active_api_key()
        if self.provider == "openrouter" and api_key:
            os.environ.setdefault("OPENROUTER_API_KEY", api_key)

        custom_provider = "openai" if self.provider == "opencode" else None

        client = LLMClient(
            model=self.model,
            api_key=api_key,
            api_base=self.api_base,
            custom_llm_provider=custom_provider,
        )

        template_details = get_template_details(template=self.schema_path)
        self._engine = SPIRESEngine(
            template_details=template_details,
            model=self.model,
            api_key=api_key,
            api_base=self.api_base,
            model_provider=custom_provider,
            client=client,
            mappers=[],
            validate_terms=False,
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
                "No LLM API key (OPENROUTER_API_KEY / OPENCODE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY) "
                "or Ollama backend configured; skipping OntoGPT LLM call."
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
            raw_completion = payload.get("raw_completion_output") if isinstance(payload, dict) else None
            ecosystems = self._collect_labels(payload, "ecosystems")
            species = self._collect_labels(payload, "species")
            carbon_pools = self._collect_labels(payload, "carbon_pools")
            carbon_processes = self._collect_labels(payload, "carbon_processes")
            environmental_factors = self._collect_labels(payload, "environmental_factors")
            geographic_locations = self._collect_labels(payload, "geographic_locations")
            methods = self._collect_labels(payload, "methods")

            has_any_data = any([
                ecosystems, species, carbon_pools, carbon_processes,
                environmental_factors, geographic_locations, methods,
            ])
            if raw_completion == "" and not has_any_data:
                return OntoGPTExtractionResult(
                    status="empty_response",
                    model=self.model,
                    schema_path=self.schema_path,
                    raw_output=payload,
                    error="LLM returned empty completion (check rate limit, quota, or credentials)",
                )

            return OntoGPTExtractionResult(
                status="success",
                model=self.model,
                schema_path=self.schema_path,
                ecosystems=ecosystems,
                species=species,
                carbon_pools=carbon_pools,
                carbon_processes=carbon_processes,
                environmental_factors=environmental_factors,
                geographic_locations=geographic_locations,
                methods=methods,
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

    def to_entity_dicts(
        self,
        res: OntoGPTExtractionResult,
        section: str = "abstract+results",
        source_doi: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Convert OntoGPTExtractionResult slots into pipeline entity dicts for SQLite/KG storage."""
        if res.status != "success":
            return []

        slot_map = [
            ("Ecosystem", res.ecosystems),
            ("Species", res.species),
            ("CarbonPool", res.carbon_pools),
            ("CarbonProcess", res.carbon_processes),
            ("EnvironmentalFactor", res.environmental_factors),
            ("GeographicEntity", res.geographic_locations),
            ("Method", res.methods),
        ]
        items: List[Dict[str, Any]] = []
        for label, values in slot_map:
            for val in values:
                clean = str(val).strip()
                if not clean:
                    continue
                items.append({
                    "text": clean,
                    "label": label,
                    "normalized": clean,
                    "section": section,
                    "source_doi": source_doi,
                    "evidence_text": f"OntoGPT SPIRES ({res.model}) extracted {label}: {clean}",
                    "score": 0.9,
                    "model": f"ontogpt:{res.model}",
                })
        return items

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
        if not isinstance(obj, dict):
            return []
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
