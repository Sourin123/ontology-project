"""GLiNER-based scientific named entity recognition with GPU/CPU management."""
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# Prevent transformers from loading system TensorFlow on 16GB RAM laptops
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from tqdm import tqdm

from config.device import clear_gpu_memory, get_available_vram, get_device

logger = logging.getLogger(__name__)

DEFAULT_LABELS = [
    "ecosystem",
    "species",
    "carbon pool",
    "carbon process",
    "environmental factor",
    "geographic location",
    "measurement method",
    "sediment",
    "soil property",
    "conservation activity",
    "dataset",
]

LABEL_TO_SCHEMA = {
    "ecosystem": "Ecosystem",
    "species": "Species",
    "carbon pool": "CarbonPool",
    "carbon process": "CarbonProcess",
    "environmental factor": "EnvironmentalFactor",
    "geographic location": "GeographicEntity",
    "measurement method": "Method",
    "sediment": "Sediment",
    "soil property": "SoilProperty",
    "conservation activity": "ConservationActivity",
    "dataset": "Dataset",
}


class GLiNERExtractor:
    """Wrapper around urchade/gliner_small-v2.1 with VRAM-aware device placement."""

    def __init__(
        self,
        model_name: str = "urchade/gliner_small-v2.1",
        device: str = "auto",
        threshold: float = 0.45,
        max_chunk_words: int = 240,
        overlap_words: int = 30,
        min_vram_gb: float = 1.2,
    ) -> None:
        self.model_name = model_name
        self.device_preference = device
        self.threshold = threshold
        self.max_chunk_words = max_chunk_words
        self.overlap_words = overlap_words
        self.min_vram_gb = min_vram_gb
        self._model = None
        self._device = None

    def _resolve_device(self) -> str:
        dev = get_device(self.device_preference)
        dev_str = str(dev)
        if dev_str.startswith("cuda"):
            avail = get_available_vram()
            if avail < self.min_vram_gb:
                logger.warning(
                    "Available VRAM (%.2f GB) < %.2f GB; falling back to CPU for GLiNER.",
                    avail,
                    self.min_vram_gb,
                )
                return "cpu"
        return dev_str

    def load(self):
        """Lazily load the GLiNER model onto the selected device."""
        if self._model is not None:
            return self._model

        from gliner import GLiNER

        self._device = self._resolve_device()
        logger.info("Loading GLiNER model '%s' on %s...", self.model_name, self._device)
        model = GLiNER.from_pretrained(self.model_name)
        try:
            model.to(self._device)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self._device != "cpu":
                logger.warning("CUDA OOM while moving GLiNER to GPU; falling back to CPU.")
                clear_gpu_memory()
                self._device = "cpu"
                model.to("cpu")
            else:
                raise

        self._model = model
        return self._model

    def unload(self) -> None:
        """Unload GLiNER from memory and clear GPU cache."""
        if self._model is not None:
            del self._model
            self._model = None
            clear_gpu_memory()
            logger.info("GLiNER model unloaded.")

    def _chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """Split long text into overlapping word-bounded chunks with char offsets."""
        if not text.strip():
            return []

        word_matches = list(re.finditer(r"\S+", text))
        if len(word_matches) <= self.max_chunk_words:
            return [{"text": text, "offset": 0}]

        chunks: List[Dict[str, Any]] = []
        step = max(1, self.max_chunk_words - self.overlap_words)
        for i in range(0, len(word_matches), step):
            end_idx = min(len(word_matches) - 1, i + self.max_chunk_words - 1)
            char_start = word_matches[i].start()
            char_end = word_matches[end_idx].end()
            chunks.append({
                "text": text[char_start:char_end],
                "offset": char_start,
            })
            if end_idx == len(word_matches) - 1:
                break
        return chunks

    @staticmethod
    def _extract_sentence_span(text: str, start: int, end: int) -> str:
        """Return the surrounding sentence containing [start:end]."""
        left = max(text.rfind(".", 0, start), text.rfind("\n", 0, start))
        right_dot = text.find(".", end)
        right_nl = text.find("\n", end)
        candidates = [c for c in (right_dot, right_nl) if c != -1]
        right = min(candidates) + 1 if candidates else len(text)
        s_start = left + 1 if left != -1 else 0
        return " ".join(text[s_start:right].split())

    def extract(
        self,
        text: str,
        labels: Optional[List[str]] = None,
        threshold: Optional[float] = None,
        section: Optional[str] = None,
        page_number: Optional[int] = None,
        source_doi: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Extract named entities from *text* using GLiNER."""
        if not text or not text.strip():
            return []

        model = self.load()
        target_labels = labels or DEFAULT_LABELS
        thr = threshold if threshold is not None else self.threshold
        now_iso = datetime.now(timezone.utc).isoformat()

        raw_results: List[Dict[str, Any]] = []
        seen_keys = set()

        for chunk in self._chunk_text(text):
            chunk_text = chunk["text"]
            offset = chunk["offset"]
            try:
                preds = model.predict_entities(chunk_text, target_labels, threshold=thr)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and self._device != "cpu":
                    logger.warning("CUDA OOM during GLiNER inference; moving model to CPU.")
                    clear_gpu_memory()
                    self._device = "cpu"
                    model.to("cpu")
                    preds = model.predict_entities(chunk_text, target_labels, threshold=thr)
                else:
                    raise

            for pred in preds:
                g_start = int(pred.get("start", 0)) + offset
                g_end = int(pred.get("end", 0)) + offset
                ent_text = pred.get("text", "").strip()
                raw_label = pred.get("label", "")
                if not ent_text:
                    continue
                dedup_key = (ent_text.lower(), raw_label, g_start, g_end)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                schema_label = LABEL_TO_SCHEMA.get(raw_label, raw_label)
                raw_results.append({
                    "text": ent_text,
                    "label": schema_label,
                    "raw_label": raw_label,
                    "score": round(float(pred.get("score", 0.0)), 4),
                    "start": g_start,
                    "end": g_end,
                    "section": section,
                    "page_number": page_number,
                    "source_doi": source_doi,
                    "evidence_text": self._extract_sentence_span(text, g_start, g_end),
                    "model": self.model_name,
                    "timestamp": now_iso,
                    "validation_status": "valid",
                })

        return raw_results

    def extract_batch(
        self,
        texts: List[str],
        labels: Optional[List[str]] = None,
        threshold: Optional[float] = None,
        batch_size: int = 4,
    ) -> List[List[Dict[str, Any]]]:
        """Process multiple texts sequentially in small batches with VRAM cleanup."""
        all_outputs: List[List[Dict[str, Any]]] = []
        for idx in tqdm(range(0, len(texts), max(1, batch_size)), desc="GLiNER extraction"):
            batch = texts[idx: idx + batch_size]
            for item in batch:
                all_outputs.append(self.extract(item, labels=labels, threshold=threshold))
            clear_gpu_memory()
        return all_outputs
