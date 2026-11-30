"""Tests for scientific extraction: measurements, Pint units, entities, relations, OntoGPT, metrics."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from evaluation.extraction_metrics import ExtractionMetrics
from extraction.entity_extractor import EntityExtractor
from extraction.evidence_validator import EvidenceValidator
from extraction.measurement_extractor import MeasurementExtractor
from extraction.ontogpt_extractor import OntoGPTExtractor
from extraction.relation_extractor import RelationExtractor


def test_measurement_extraction_and_pint_conversion(sample_text):
    ext = MeasurementExtractor()
    records = ext.extract(sample_text, source_info={"section": "results", "page": 1})

    by_param = {}
    for r in records:
        by_param.setdefault(r.parameter_type, []).append(r)

    assert "soil_organic_carbon_stock" in by_param
    soc = by_param["soil_organic_carbon_stock"][0]
    assert soc.value_mean == 185.3
    assert soc.value_std == 42.7
    assert soc.normalized_value == 185.3
    assert soc.normalized_unit == "Mg C ha-1"
    assert soc.evidence_text

    assert "above_ground_biomass_carbon" in by_param
    assert by_param["above_ground_biomass_carbon"][0].normalized_value == 95.2

    # 150 g C m^-2 yr^-1 == 1.5 Mg C ha^-1 yr^-1
    assert "carbon_burial_rate" in by_param
    burial = by_param["carbon_burial_rate"][0]
    assert abs(burial.normalized_value - 1.5) < 1e-4
    assert burial.normalized_unit == "Mg C ha-1 yr-1"

    assert "carbon_sequestration_rate" in by_param
    assert "carbon_concentration" in by_param
    assert "carbon_density" in by_param
    assert "salinity" in by_param
    assert "soil_ph" in by_param
    assert "temperature" in by_param


def test_ambiguous_unit_marked_for_review():
    ext = MeasurementExtractor()
    val, unit, ambiguous = ext.normalize_unit(50.0, "Mg/ha", "soil_organic_carbon_stock")
    assert val == 50.0
    assert ambiguous is True


def test_entity_and_relation_extraction_with_epistemic_status(sample_text):
    ent_ext = EntityExtractor(use_gliner=False)
    entities = ent_ext.extract_all(sample_text, section="results", page_number=1, source_doi="10.1234/x")

    labels = {e["label"] for e in entities}
    assert "Ecosystem" in labels
    assert "CarbonPool" in labels
    assert "Species" in labels
    assert any(e["text"] == "Rhizophora apiculata" for e in entities)

    rel_ext = RelationExtractor()
    relations = rel_ext.extract(sample_text, entities, section="discussion", page_number=1)
    assert len(relations) >= 1

    # Ensure hypothesis sentence is labeled 'hypothesis', never 'explicit'
    hyp_rels = [r for r in relations if "hypothesize" in r["evidence_text"].lower()]
    assert hyp_rels
    assert all(r["type"] == "hypothesis" for r in hyp_rels)


def test_evidence_validator():
    val = EvidenceValidator()
    bad_ent = {"text": "   ", "label": "Ecosystem"}
    assert val.validate_entity(bad_ent)["valid"] is False

    bad_rel = {
        "subject_text": "mangrove",
        "predicate": "hasCarbonPool",
        "object_text": "mangrove",
        "evidence_text": "mangrove has mangrove",
    }
    assert val.validate_relation(bad_rel)["valid"] is False


def test_ontogpt_skips_cleanly_without_credentials(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

    og = OntoGPTExtractor(model="gpt-4o-mini")
    res = og.extract("Mangroves store soil organic carbon.")
    assert res.status in ("skipped_no_credentials", "skipped_not_installed")


def test_ontogpt_openrouter_model_resolution(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-dummy")
    monkeypatch.delenv("ONTOGPT_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    og = OntoGPTExtractor(model="gpt-4o-mini")
    assert og.is_llm_configured() is True
    assert og.provider == "openrouter"
    assert og.model == "openrouter/openai/gpt-4o-mini"

    og_custom = OntoGPTExtractor(model="google/gemini-2.0-flash-001")
    assert og_custom.model == "openrouter/google/gemini-2.0-flash-001"

    eng = og._get_engine()
    assert eng.client.custom_llm_provider == "openrouter"
    assert eng.client.model == "openai/gpt-4o-mini"


def test_ontogpt_opencode_provider_configuration(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("OPENCODE_API_KEY", "sk-opencode-test-dummy")
    monkeypatch.setenv("OPENCODE_API_BASE", "https://opencode.ai/zen/v1")
    monkeypatch.delenv("ONTOGPT_MODEL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    og = OntoGPTExtractor(model="opencode/big-pickle")
    assert og.is_llm_configured() is True
    assert og.provider == "opencode"
    assert og.model == "big-pickle"
    assert og.api_base == "https://opencode.ai/zen/v1"

    eng = og._get_engine()
    assert eng.client.custom_llm_provider == "openai"
    assert eng.client.api_base == "https://opencode.ai/zen/v1"
    assert eng.client.api_key == "sk-opencode-test-dummy"


def test_blue_carbon_linkml_schema_compiles_with_ontogpt():
    from ontogpt.io.template_loader import get_template_details

    schema_path = str(Path(__file__).resolve().parent.parent / "ontology" / "blue_carbon.yaml")
    cls, mod, pycls, sv = get_template_details(schema_path)
    assert cls.name == "BlueCarbonStudy"
    assert pycls.__name__ == "BlueCarbonStudy"
    assert "ScientificObservation" in sv.all_classes()


def test_ontogpt_with_mocked_spires_engine(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy-not-real")
    og = OntoGPTExtractor(model="gpt-4o-mini")
    assert og.is_llm_configured() is True

    mock_engine = MagicMock()
    mock_engine.extract_from_text.return_value = {
        "extracted_object": {
            "ecosystems": [{"label": "Mangrove"}],
            "carbon_pools": [{"label": "Soil Organic Carbon"}],
        }
    }
    with patch.object(og, "_get_engine", return_value=mock_engine):
        res = og.extract("Mangroves store soil organic carbon.")
        assert res.status == "success"
        assert res.ecosystems == ["Mangrove"]
        assert res.carbon_pools == ["Soil Organic Carbon"]

    mock_engine.extract_from_text.return_value = {
        "raw_completion_output": "",
        "extracted_object": {"ecosystems": []},
    }
    with patch.object(og, "_get_engine", return_value=mock_engine):
        res_empty = og.extract("Mangroves store soil organic carbon.")
        assert res_empty.status == "empty_response"


def test_annotated_sample_evaluation():
    eval_path = Path(__file__).parent / "fixtures" / "annotated_eval_sample.json"
    sample = json.loads(eval_path.read_text(encoding="utf-8"))

    ent_ext = EntityExtractor(use_gliner=False)
    entities = ent_ext.extract_all(sample["text"])
    relations = RelationExtractor().extract(sample["text"], entities)
    measurements = MeasurementExtractor().extract(sample["text"])

    metrics = ExtractionMetrics()
    ner_m = metrics.compute_ner_metrics(entities, sample["gold_entities"])
    rel_m = metrics.compute_relation_metrics(relations, sample["gold_relations"])
    meas_m = metrics.compute_measurement_metrics(measurements, sample["gold_measurements"])

    assert ner_m["recall"] >= 0.75
    assert rel_m["recall"] >= 0.5
    assert meas_m["value_accuracy"] >= 0.8
    assert meas_m["unit_accuracy"] >= 0.8
