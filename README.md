# Blue Carbon Literature Extraction & Knowledge Graph (`BLUE_CARBON_KG`)

An end-to-end, locally runnable scientific NLP, ontology engineering, and knowledge graph construction pipeline for **Blue Carbon** literature across **Mangrove**, **Seagrass Meadow**, and **Salt Marsh** ecosystems.

---

## Table of Contents

1. [Project Overview & Scientific Scope](#1-project-overview--scientific-scope)
2. [System Architecture](#2-system-architecture)
3. [Hardware Requirements & Resource Management](#3-hardware-requirements--resource-management)
4. [Installation Guide](#4-installation-guide)
5. [Configuration & Credentials](#5-configuration--credentials)
6. [CLI Usage & Pipeline Stages](#6-cli-usage--pipeline-stages)
7. [Module & Schema Reference](#7-module--schema-reference)
8. [Ontology Design & Protégé Usage](#8-ontology-design--protégé-usage)
9. [Scientific Data Integrity & Provenance Rules](#9-scientific-data-integrity--provenance-rules)
10. [Testing, Evaluation & Verified Results](#10-testing-evaluation--verified-results)
11. [Project Directory Layout](#11-project-directory-layout)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Project Overview & Scientific Scope

**Research Objective:** Automatically collect peer-reviewed Blue Carbon literature, retrieve legally open-access full texts, extract ontology-grounded entities, relationships, and quantitative measurements with full provenance, and build a validated **OWL 2 / RDF Knowledge Graph**.

- **Target Ecosystems:**
  1. **Mangrove** (`bc:Mangrove`)
  2. **Seagrass Meadow** (`bc:SeagrassMeadow`)
  3. **Salt Marsh** (`bc:SaltMarsh`)
  4. **Cross-Ecosystem / Coastal Wetland** studies (`bc:CoastalWetland`)
- **Primary Extraction Frameworks:**
  - **OntoGPT (`1.2.0`) SPIRES** engine driven by a custom LinkML schema (`ontology/blue_carbon.yaml`) with configurable LLM backend.
  - **GLiNER (`urchade/gliner_small-v2.1`)** lightweight zero-shot scientific NER running on CUDA or CPU.
  - **Pint** unit normalization for scientific carbon stocks, sequestration/burial rates, emissions, biomass, depth, salinity, temperature, and soil pH.
- **Storage & Semantics:** SQLite (`WAL` mode via SQLAlchemy), RDFLib, Owlready2 + HermiT reasoner, PySHACL, PROV-O, SOSA/SSN, QUDT, and GeoSPARQL.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["1. Literature Discovery\n(OpenAlex, Crossref, S2)"] --> B["SQLite + Deduplication\n(DOI & Jaccard Title)"]
    B --> C["2. Legal OA Resolver & Downloader\n(OA Locations, Unpaywall, SHA-256)"]
    C --> D["3. PDF Processing\n(PyMuPDF, Tables, Optional GROBID & OCR)"]
    D --> E["4. Knowledge Extraction\n(GLiNER GPU/CPU, OntoGPT SPIRES, Pint)"]
    E --> F["Evidence JSON & Pydantic Validation"]
    F --> G["5. OWL 2 Ontology\n(.owl, .ttl, .jsonld)"]
    F --> H["6. RDF Knowledge Graph\n(SOSA Observations + PROV-O)"]
    G --> H
    H --> I["7. Validation\n(HermiT, PySHACL, SPARQL CQs)"]
```

---

## 3. Hardware Requirements & Resource Management

Designed specifically to run smoothly on a local mid-range laptop without requiring large local LLMs (`>=7B`) or cloud infrastructure:

- **Target Baseline Hardware (Verified):**
  - **CPU:** AMD Ryzen 5 5600H (or comparable 6+ core x86_64 CPU)
  - **GPU:** NVIDIA GeForce GTX 1650 (4 GB VRAM, CUDA 12.1)
  - **System RAM:** 16 GB
  - **OS:** Windows 11, WSL2, or Linux
- **Built-In Hardware Safeguards (`config/device.py` & `config/settings.yaml`):**
  - `--device auto|cpu|cuda` with automatic VRAM inspection (`get_available_vram()`).
  - Automatic CPU fallback if free VRAM is below `1.2 GB` or if CUDA OOM occurs during GLiNER inference.
  - Sequential model loading/unloading via `ModelManager` and `clear_gpu_memory()` (`torch.cuda.empty_cache()` + `gc.collect()`).
  - Word-bounded overlapping chunking (`max_chunk_words=240`, `overlap_words=30`) to keep GLiNER token lengths safe.
  - TensorFlow suppressed (`USE_TF=0`, `TRANSFORMERS_NO_TF=1`) so `transformers` does not import heavy unused TF runtimes on 16 GB RAM.
  - Default sequential processing (`--workers 1`) for PDF downloads and parsing.

---

## 4. Installation Guide

### 4.1 Prerequisites

- **Python:** 3.10 – 3.12 (verified on **Python 3.12.10**).
- **Java (JRE/JDK):** Optional/recommended for running the bundled **HermiT** OWL 2 reasoner via Owlready2 (`--stage validation`).
- **Docker Desktop (optional):** Only needed if running a local GROBID service.
- **Tesseract OCR (optional):** Only needed for scanned PDFs without embedded text.

### 4.2 Create Virtual Environment

```powershell
cd "d:\ontology project\BLUE_CARBON_KG"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> **Tip (Windows):** If PyTorch with CUDA (`torch==2.4.1+cu121`) is already installed in your base Python environment and you want to share it instead of re-downloading ~2.5 GB, create the venv with `--system-site-packages`:
> ```powershell
> python -m venv .venv --system-site-packages
> ```

### 4.3 Install PyTorch with CUDA (for GTX 1650 / CUDA 12.1)

If PyTorch CUDA is not already installed:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Verify PyTorch and CUDA detection:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

### 4.4 Install Project Dependencies

```powershell
pip install -r requirements.txt
```

> **Important Version Pinning Note:** `requirements.txt` pins `transformers>=4.51.3,<5.0.0`, `huggingface_hub>=0.21.4,<1.0`, and `sentencepiece<0.2.1`. `transformers >= 5.0` disables PyTorch `< 2.6` (breaking `2.4.1+cu121`), and `sentencepiece >= 0.2.3` requires `protobuf >= 5.26`. Keep these constraints intact when installing on CUDA 12.1 + PyTorch 2.4.x.

### 4.5 Optional External Services (Docker / GROBID & Tesseract OCR)

- **Docker & GROBID are strictly optional**: By default (`pdf_processing.use_grobid: false`), `BLUE_CARBON_KG` runs **100% natively in Python** using PyMuPDF without Docker.
- **If you want GROBID (lightweight CRF container) on Windows 11 Home:**
  1. Windows 11 Home requires **WSL2** for Docker Desktop (Hyper-V is not available on Home editions). Open an **Administrator PowerShell** and install WSL2:
     ```powershell
     wsl --install
     ```
  2. **Reboot Windows**, then install **Docker Desktop**:
     ```powershell
     winget install Docker.DockerDesktop
     ```
  3. Launch **Docker Desktop** (confirm **Use WSL 2 based engine** is enabled), then run the diagnostic / startup script:
     ```powershell
     .\scripts\check_docker_grobid.ps1
     ```
     Or start the memory-capped lightweight CRF container (`lfoppiano/grobid:0.8.0`, capped at `2 GB` RAM in [docker-compose.yml](docker-compose.yml)):
     ```powershell
     docker compose up -d grobid
     ```
  4. Verify `http://localhost:8070/api/isalive` returns `true`, and set `pdf_processing.use_grobid: true` in [config/settings.yaml](config/settings.yaml).
- **Tesseract OCR (optional, for scanned PDFs):**
  - Windows: `winget install UB-Mannheim.TesseractOCR`
  - Ubuntu / WSL2: `sudo apt-get install tesseract-ocr`
  Ensure `tesseract` is available on `PATH`.

---

## 5. Configuration & Credentials

Copy the environment template and configure credentials as needed:

```powershell
Copy-Item .env.example .env
```

### Environment Variables (`.env`)

| Variable | Required? | Purpose |
| :--- | :--- | :--- |
| `OPENROUTER_API_KEY` | Optional (for OntoGPT via OpenRouter) | Enables `OntoGPTExtractor` (`SPIRESEngine`) using OpenRouter models (e.g., `ONTOGPT_MODEL=openrouter/openai/gpt-4o-mini`). |
| `OPENCODE_API_KEY` | Optional (for OntoGPT via OpenCode Zen) | Enables `OntoGPTExtractor` (`SPIRESEngine`) using OpenCode's OpenAI-compatible API (`OPENCODE_API_BASE=https://opencode.ai/zen/v1`, e.g. `ONTOGPT_MODEL=opencode/big-pickle`). |
| `OPENCODE_API_BASE` | Optional (default `https://opencode.ai/zen/v1`) | Base URL for OpenCode Zen API. |
| `LLM_PROVIDER` | Optional (`auto`, `openrouter`, `opencode`, `openai`, `anthropic`, `ollama`) | Explicitly selects which configured provider to use when multiple keys are present in `.env`. |
| `OPENAI_API_KEY` | Optional (for OntoGPT cloud LLM) | Enables `OntoGPTExtractor` (`SPIRESEngine`) using OpenAI models directly. |
| `ANTHROPIC_API_KEY` | Optional (alternative LLM) | Enables OntoGPT via Anthropic models (via LiteLLM). |
| `ONTOGPT_MODEL` | Optional (default `gpt-4o-mini`) | Model name for OntoGPT (e.g., `openrouter/openai/gpt-4o-mini`, `opencode/big-pickle`, or `ollama/llama3`). |
| `OLLAMA_BASE_URL` | Optional (for local LLM) | Local Ollama endpoint (e.g., `http://localhost:11434`) to run OntoGPT without cloud APIs. |
| `OPENALEX_EMAIL` | Recommended | Enables OpenAlex polite pool (faster, reliable rate limits). |
| `CROSSREF_EMAIL` | Recommended | Enables Crossref polite pool via `User-Agent` / `mailto`. |
| `UNPAYWALL_EMAIL` | Recommended | Required by Unpaywall API for legal open-access PDF resolution. |
| `S2_API_KEY` | Optional | Avoids strict unauthenticated HTTP `429` throttling on Semantic Scholar. |
| `DEVICE` | Optional (default `auto`) | Overrides `hardware.device` (`auto`, `cpu`, or `cuda`). |
| `GROBID_URL` | Optional (default `http://localhost:8070`) | Local GROBID REST API base URL. |

> If no LLM key or local Ollama endpoint is configured, OntoGPT SPIRES calls are skipped cleanly (`skipped_no_credentials`) while GLiNER NER, rule-based domain extraction, Pint numerical extraction, OWL 2 ontology generation, RDF construction, and PySHACL/HermiT validation run normally.

### YAML Configuration Files

- [config/settings.yaml](config/settings.yaml): Controls device preference, batch size, collection targets (`1000` total: `250` mangrove, `250` seagrass, `250` salt marsh, `250` cross-ecosystem), year range (`2000–2026`), rate limits, download sizes/retries, GROBID/OCR toggles, GLiNER/OntoGPT parameters, IRIs, and SQLite path.
- [config/search_queries.yaml](config/search_queries.yaml): Defines ecosystem, carbon, environmental, and methodology keywords along with curated per-ecosystem query combinations.
- [config/ontology_schema.yaml](config/ontology_schema.yaml): Reference mapping of external ontology prefixes, class hierarchy, and object/datatype properties.

---

## 6. CLI Usage & Pipeline Stages

All pipeline operations are exposed through [main.py](main.py). Invoke via the virtual environment Python executable:

```powershell
.\.venv\Scripts\python.exe main.py --help
```

### CLI Options

| Flag | Values / Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--stage` | `literature`, `download`, `pdf_processing`, `extraction`, `ontology`, `knowledge_graph`, `validation`, `all` | *(required)* | Pipeline stage(s) to execute. |
| `--ecosystem` | `mangrove`, `seagrass`, `salt_marsh`, `cross_ecosystem`, `all` | `all` | Filter literature discovery by ecosystem bucket. |
| `--limit` | `int` | `None` | Maximum records/documents to process in the run. |
| `--resume` | flag | `False` | Resume from saved SQLite checkpoints / skip completed items. |
| `--device` | `auto`, `cpu`, `cuda` | `auto` | Inference device for GLiNER. |
| `--workers` | `int` | `1` | Worker count (clamped `1–4` for laptop memory safety). |
| `--config` | file path | `config/settings.yaml` | Custom configuration YAML path. |
| `--dry-run` | flag | `False` | Query APIs / enumerate download candidates without writing DB rows or PDFs. |
| `--verbose` | flag | `False` | Enable `DEBUG` console and file logging. |

### Recommended Execution Sequence

```powershell
# 1. Dry-run literature discovery to inspect API counts without DB writes
.\.venv\Scripts\python.exe main.py --stage literature --ecosystem mangrove --limit 20 --dry-run

# 2. Discover & deduplicate up to 1,000 publications across all ecosystems (resumable)
.\.venv\Scripts\python.exe main.py --stage literature --ecosystem all --limit 1000 --resume

# 3. Legally resolve and download open-access PDFs (non-OA records stay metadata_only)
.\.venv\Scripts\python.exe main.py --stage download --limit 250 --resume

# 4. Parse downloaded PDFs (PyMuPDF sections, tables, optional GROBID/OCR)
.\.venv\Scripts\python.exe main.py --stage pdf_processing --resume

# 5. Extract entities, relations, measurements, and evidence JSON (GPU-accelerated)
.\.venv\Scripts\python.exe main.py --stage extraction --device auto --resume

# 6. Build the formal OWL 2 Blue Carbon Ontology (.owl, .ttl, .jsonld)
.\.venv\Scripts\python.exe main.py --stage ontology

# 7. Populate the RDF Knowledge Graph with PROV-O provenance
.\.venv\Scripts\python.exe main.py --stage knowledge_graph

# 8. Validate with HermiT, PySHACL, and SPARQL competency questions
.\.venv\Scripts\python.exe main.py --stage validation

# Or run the entire pipeline end-to-end:
.\.venv\Scripts\python.exe main.py --stage all --ecosystem all --limit 1000 --device auto --workers 1 --resume
```

Each run prints a structured stage summary and writes a timestamped YAML execution report into `logs/run_YYYYMMDD_HHMMSS.yaml`.

---

## 7. Module & Schema Reference

### 7.1 SQLite Database (`config/database.py`)

| Table | ORM Class | Key Contents |
| :--- | :--- | :--- |
| `publications` | `Publication` | Normalized `doi` (unique), `title`, JSON `authors`, `year`, `journal`, `abstract`, `source_url`, `pdf_path`, `license_status`, `open_access`, `download_status`, `sha256_checksum`, `ecosystem`, `is_duplicate`, `duplicate_of_id`. |
| `search_logs` | `SearchLog` | API source, query string, ecosystem, result counts, page/cursor tracking. |
| `pdf_documents` | `PDFDocument` | File path, byte size, page count, `grobid_processed`, `ocr_used`, `sections_json`, `tables_json`, `references_json`, `processing_status`. |
| `extracted_entities` | `ExtractedEntity` | `entity_type`, `entity_text`, `normalized_text`, `section`, `page_number`, `evidence_text`, `source_doi`, `confidence`, `extraction_model`, `validation_status`. |
| `extracted_relations` | `ExtractedRelation` | `subject_text`, `predicate`, `object_text`, `relation_type` (epistemic status), `evidence_text`, `section`, `page_number`, `confidence`. |
| `extracted_measurements` | `ExtractedMeasurement` | `parameter_type`, `raw_value`, `raw_unit`, `normalized_value`, `normalized_unit`, `value_min/max/mean/std`, `ecosystem`, `species`, `sampling_depth`, `measurement_method`, `ambiguous`, `evidence_text`. |
| `rdf_triples` | `RDFTriple` | Materialized `(subject_uri, predicate_uri, object_uri_or_literal, source_publication_id)` audit table. |
| `pipeline_checkpoints` | `PipelineCheckpoint` | Stage status, cursor/offset bookmarks, processed and error counts for resumable runs. |

### 7.2 Numerical Measurement Extraction (`extraction/measurement_extractor.py`)

Uses regex patterns paired with a domain-extended **Pint** `UnitRegistry` (`Mg`, `t`, `ha`, `yr`, `PSU`, `ppt`, `‰`, `percent`) and Pydantic `MeasurementRecord` validation:

| Parameter Type | Example Input | Canonical Normalized Unit | Ambiguity / Separation Rule |
| :--- | :--- | :--- | :--- |
| `soil_organic_carbon_stock` | `185.3 ± 42.7 Mg C ha⁻¹` | `Mg C ha-1` | Separated from biomass & rates; bare `Mg/ha` flagged `ambiguous=True`. |
| `above_ground_biomass_carbon` | `95.2 Mg C ha⁻¹` (with AGB context) | `Mg C ha-1` | Triggered strictly by local AGB keywords. |
| `below_ground_biomass_carbon` | `40.5 Mg C ha⁻¹` (with BGB/root context) | `Mg C ha-1` | Triggered strictly by local BGB/root keywords. |
| `carbon_sequestration_rate` | `1.2 to 3.8 Mg C ha⁻¹ yr⁻¹` | `Mg C ha-1 yr-1` | Time-rate unit (`yr⁻¹`) prevents confusion with stock. |
| `carbon_burial_rate` | `150 g C m⁻² yr⁻¹` | `Mg C ha-1 yr-1` (`1.5`) | Triggered by burial context + rate units. |
| `carbon_concentration` | `4.5 %` or `45 g kg⁻¹` | `%` | Never conflated with stocks or densities. |
| `carbon_density` | `0.032 g C cm⁻³` | `g C cm-3` / `g cm-3` | Volume density normalized cleanly. |
| `carbon_emission` | `CO2 flux 2.1 µmol m⁻² s⁻¹` | Raw preserved (`ambiguous=True` if unmapped) | Distinguishes GHG fluxes from sequestration. |
| `sampling_depth` | `depth of 0-30 cm` / `1 m` | `cm` | Converted to centimeters. |
| `salinity`, `temperature`, `soil_ph` | `15-35 PSU`, `24.5°C`, `pH 5.2-7.1` | `PSU`, `degC`, `pH` | Environmental covariates bound to local sentence context. |

---

## 8. Ontology Design & Protégé Usage

### 8.1 LinkML Extraction Schema (`ontology/blue_carbon.yaml`)

Defines the root `BlueCarbonStudy` template and all 14 domain classes (`Ecosystem`, `Species`, `CarbonPool`, `CarbonProcess`, `EnvironmentalFactor`, `GeographicEntity`, `Measurement`, `ScientificObservation`, `Method`, `ResearchPaper`, `Dataset`, `ConservationActivity`, `Sediment`, `SoilProperty`) plus `EpistemicStatusEnum` for OntoGPT `SPIRESEngine`. Verified compilable via `ontogpt.io.template_loader.get_template_details()`.

### 8.2 OWL 2 Ontology (`ontology/ontology_builder.py`)

- **Base IRI:** `http://purl.org/bluecarbon/ontology/`
- **Selective Standard Reuse (no bloated full-ontology imports):**
  - **PROV-O:** `prov:Entity`, `prov:Activity`, `prov:wasGeneratedBy`, `prov:wasDerivedFrom`
  - **SOSA/SSN:** `sosa:Observation`, `sosa:Procedure`, `sosa:observedProperty`, `sosa:hasResult`, `sosa:usedProcedure`, `sosa:hasFeatureOfInterest`
  - **QUDT:** `qudt:QuantityValue`, `qudt:numericValue`
  - **GeoSPARQL:** `geo:Feature`
  - **ENVO / SKOS / DCTERMS:** `skos:closeMatch` links to ENVO terms (`ENVO:01000254`, `ENVO:01000181`, `ENVO:01000053`, `ENVO:01000054`, `ENVO:00000143`)
- **Disjointness Axioms:** `bc:Mangrove`, `bc:SeagrassMeadow`, and `bc:SaltMarsh` are pairwise `owl:disjointWith`.
- **Observation-Centric Rule:** Measurements are **never** attached as static properties on an ecosystem class; every reported measurement generates a separate `bc:ScientificObservation` (`sosa:Observation`) individual linking ecosystem, parameter/pool, `bc:Measurement`, sampling depth, method, location, paper, and `bc:EvidenceSpan`.

### 8.3 Opening in Protégé

1. Generate or update the ontology via `.\.venv\Scripts\python.exe main.py --stage ontology`.
2. Open `ontology/blue_carbon.owl` (schema only) or `data/rdf/blue_carbon_kg.owl` (schema + populated instances) in **Protégé 5.6+**.
3. Run **Reasoner -> HermiT** to inspect inferred hierarchy and confirm zero unsatisfiable classes.

---

## 9. Scientific Data Integrity & Provenance Rules

1. **Legal Open-Access Only:** `OAResolver` resolves OpenAlex OA locations, Unpaywall, Semantic Scholar OA PDFs, and direct PDF URLs. Paywalled/403 URLs are never bypassed; inaccessible documents retain full metadata with `download_status="metadata_only"` or `"failed"`.
2. **Epistemic Status Isolation:** `RelationExtractor` classifies each sentence as `explicit`, `experimental_finding`, `review_summary`, `model_inferred`, or `hypothesis`. In `RDFGenerator`, `hypothesis`, `hypothetical`, and `model_inferred` assertions are **isolated as `bc:EvidenceSpan` claim nodes** tagged with `bc:hasEpistemicStatus` and are **never** emitted as direct factual triples unless explicitly overridden.
3. **Full Source Traceability:** Every observation and entity carries `prov:wasGeneratedBy`, `prov:wasDerivedFrom`, `bc:reportedIn`, extraction timestamp, model identifier, and verbatim sentence evidence (`bc:supportedByEvidence` -> `bc:EvidenceSpan`).
4. **No Synthetic Data in Production Graphs:** Synthetic fixtures live strictly under `tests/fixtures/` and run against isolated temporary databases during `pytest`.

---

## 10. Testing, Evaluation & Verified Results

### 10.1 Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

- **Verified Result:** `30 passed in 17.41s` (0 warnings) across:
  - [test_database.py](tests/test_database.py) — schema creation, DOI uniqueness, search logs, checkpoints, rollback.
  - [test_literature.py](tests/test_literature.py) — DOI/title normalization, OpenAlex/Crossref/Semantic Scholar parsing, deduplication, dry-run safety.
  - [test_downloader.py](tests/test_downloader.py) — `%PDF` magic bytes, SHA-256 checksums, resume skipping, OA resolution order.
  - [test_pdf_processing.py](tests/test_pdf_processing.py) — PyMuPDF text/block/section extraction, drawn grid table extraction, GROBID TEI XML parsing, OCR detection.
  - [test_extraction.py](tests/test_extraction.py) — measurement regex + Pint conversions, ambiguous unit flagging, epistemic relation separation, Pydantic `EvidenceValidator`, OntoGPT LinkML compilation & mocked `SPIRESEngine`, and annotated evaluation metrics (`ExtractionMetrics`).
  - [test_ontology.py](tests/test_ontology.py) — OWL 2 class/property generation, `.owl`/`.ttl`/`.jsonld` serialization, `EntityResolver`, `OntologyMapper`, `OntologyValidator`.
  - [test_knowledge_graph.py](tests/test_knowledge_graph.py) — RDF generation, hypothesis isolation, PySHACL conformance, provenance completeness, SPARQL competency queries, and CLI `--stage ontology` test.

### 10.2 Verified Live Pilot Pipeline Run (`RTX/GTX 1650 CUDA`)

Executed all 7 stages end-to-end on real scholarly records (`--limit 24` literature discovery across all 4 ecosystem categories):

| Stage | Observed Metrics |
| :--- | :--- |
| `literature` | `16` unique publications discovered (`4` mangrove, `4` seagrass, `4` salt marsh, `4` cross-ecosystem), `0` errors |
| `download` | `15` attempted -> `5` legal OA PDFs downloaded (`data/raw_papers/`), `8` publisher 403/HTML blocked, `2` `metadata_only` |
| `pdf_processing` | `5` PDFs parsed via PyMuPDF, `0` failed, `12` tables extracted (`data/processed/`) |
| `extraction` | Ran GLiNER `urchade/gliner_small-v2.1` on `cuda` (GTX 1650): `2,488` entities, `803` relations, `19` measurements, `239` invalid candidates filtered, `0` failed (`data/extracted/`) |
| `ontology` | Generated `blue_carbon.owl`, `blue_carbon.ttl`, `blue_carbon.jsonld` |
| `knowledge_graph` | `23,169` total RDF triples (`22,858` instance triples), `47` hypotheses isolated, `5,743` duplicate assertions skipped (`data/rdf/`) |
| `validation` | `shacl_valid: True` (`0` violations), `owl_consistent: True` (`hermit_consistent`), `39` OWL classes, `32` properties, `provenance_completeness: 1.0`, `3/5` SPARQL CQs returned bindings |

---

## 11. Project Directory Layout

```text
BLUE_CARBON_KG/
├── config/
│   ├── database.py           # SQLAlchemy ORM models & SQLite session/checkpoint helpers
│   ├── device.py             # CUDA/CPU selection, VRAM guard, ModelManager
│   ├── ontology_schema.yaml  # Ontology prefix/class/property reference schema
│   ├── search_queries.yaml   # Curated Blue Carbon search keywords & combinations
│   └── settings.yaml         # Pipeline, hardware, API, and logging settings
├── literature/
│   ├── openalex_collector.py # OpenAlex cursor-paginated collector
│   ├── crossref_collector.py # Crossref offset-paginated collector
│   ├── semantic_collector.py # Semantic Scholar API collector
│   └── deduplication.py      # DOI normalization & Jaccard title deduplication
├── downloader/
│   ├── oa_resolver.py        # Legal OA PDF URL resolver (OpenAlex -> Unpaywall -> S2)
│   ├── pdf_downloader.py     # Resumable downloader with SHA-256 & metadata JSON
│   └── download_validator.py # PDF integrity & batch checksum validation
├── pdf_processing/
│   ├── text_extractor.py     # PyMuPDF text, coordinates, metadata & section splitter
│   ├── grobid_parser.py      # Optional GROBID TEI/XML section, table & reference parser
│   ├── table_extractor.py    # PyMuPDF find_tables() + optional Camelot extraction
│   └── ocr_processor.py      # Sparse-text detection & Tesseract OCR fallback
├── extraction/
│   ├── gliner_extractor.py   # GLiNER small v2.1 CUDA/CPU chunked NER extractor
│   ├── ontogpt_extractor.py  # OntoGPT SPIRESEngine LinkML extractor wrapper
│   ├── measurement_extractor.py # Pint-normalized scientific numerical extractor
│   ├── entity_extractor.py   # Combined GLiNER + domain lexicon/species extractor
│   ├── relation_extractor.py # Typed relation + epistemic status classifier
│   └── evidence_validator.py # Pydantic validation of entities, relations & measurements
├── ontology/
│   ├── blue_carbon.yaml      # LinkML extraction schema for OntoGPT
│   ├── ontology_builder.py   # OWL 2 builder (.owl, .ttl, .jsonld)
│   ├── entity_resolver.py    # Cross-paper canonicalization & slugification
│   ├── ontology_mapper.py    # Maps extracted mentions/predicates to OWL IRIs
│   └── blue_carbon.{owl,ttl,jsonld}
├── knowledge_graph/
│   ├── rdf_generator.py      # Observation-centric RDF builder + hypothesis isolation
│   ├── provenance.py         # PROV-O Activity/Entity/EvidenceSpan generator
│   ├── shacl_shapes.ttl      # SHACL constraints for papers, observations & methods
│   └── graph_validator.py    # PySHACL, OWL checks & 5 SPARQL competency queries
├── evaluation/
│   ├── extraction_metrics.py # Precision/Recall/F1 & measurement accuracy metrics
│   ├── ontology_validation.py # OWL structural checks & Owlready2/HermiT reasoner
│   └── graph_evaluation.py   # Triple statistics, provenance completeness & SPARQL runner
├── data/                     # raw_papers/, metadata/, processed/, extracted/, rdf/, blue_carbon.db
├── logs/                     # blue_carbon.log & run_*.yaml reports
├── tests/                    # 30 pytest tests & synthetic evaluation fixtures
├── main.py                   # Click CLI pipeline orchestrator
├── requirements.txt          # Verified dependency pins
├── .env.example              # Environment variable template
└── README.md                 # Project documentation
```

---

## 12. Troubleshooting

- **Windows Store `python.exe` fails inside restricted shells:** Run the venv interpreter directly via `.\.venv\Scripts\python.exe` instead of global `python`.
- **`transformers` disables PyTorch `2.4.1+cu121`:** Ensure `transformers<5.0.0` (`4.57.6`) is installed as specified in `requirements.txt`.
- **`sentencepiece` `ImportError: cannot import name 'runtime_version' from 'google.protobuf'`:** Ensure `sentencepiece<0.2.1` (`0.2.0`) is installed when sharing global `protobuf 4.x`.
- **CUDA Out of Memory on 4 GB GTX 1650:** Run with `--device cpu` or reduce `extraction.gliner.batch_size` to `1` or `2` in `config/settings.yaml`.
- **Semantic Scholar HTTP `429` rate limits:** Set `S2_API_KEY` in `.env`; without an API key, `SemanticScholarCollector` automatically skips remaining queries after repeated `429` responses so OpenAlex and Crossref are not delayed.
- **OntoGPT skipped (`skipped_no_credentials`):** Configure `OPENAI_API_KEY` (or a local Ollama model via `ONTOGPT_MODEL=ollama/llama3` and `OLLAMA_BASE_URL`) in `.env`.
- **Docker fails (`docker` not recognized / WSL not installed):** Docker is **not required** unless you want GROBID. Run `.\scripts\check_docker_grobid.ps1` to diagnose WSL2/Docker on Windows 11 Home (`wsl --install` -> reboot -> `winget install Docker.DockerDesktop` -> `docker compose up -d grobid`), or keep `use_grobid: false` to use PyMuPDF natively.
- **GROBID unavailable (`grobid_used: 0`):** Start the GROBID container (`docker compose up -d grobid`) and set `pdf_processing.use_grobid: true` in `config/settings.yaml`, or leave it `false` to rely on PyMuPDF.
