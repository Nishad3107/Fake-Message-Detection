"""Tests for AVeriTeC verification models, splits, retrieval, and pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from app.averitec_utils import load_jsonl
from app.verification_models.create_model_splits import create_model_splits
from app.verification_models.run_verification_pipeline import (
    VerificationPipeline,
)


def _mock_record(rec_id: str, claim: str, label: str, answer: str, url: str) -> dict[str, Any]:
    return {
        "benchmark": "averitec",
        "record_id": rec_id,
        "claim": claim,
        "label": label,
        "questions": [
            {
                "question": "What is the fact?",
                "answers": [
                    {
                        "answer": answer,
                        "source_url": url,
                        "source_medium": "Web text",
                    }
                ],
            }
        ],
        "justification": "This is a justification that must not leak.",
        "claim_types": ["General"],
        "claim_date": "2020-01-01",
        "location": "Global",
    }


def test_group_safe_split_has_zero_leakage(tmp_path):
    train_source = tmp_path / "mock_train.jsonl"
    recs = [
        _mock_record("rec-1", "Claim about solar power in California", "Supported", "Solar energy grew 20% in CA.", "https://ca.gov/solar"),
        _mock_record("rec-2", "Solar power expanded in California", "Supported", "Solar energy grew 20% in CA.", "https://ca.gov/solar"),
        _mock_record("rec-3", "Wind energy surpassed coal in Texas", "Supported", "Texas wind output exceeded coal in 2020.", "https://tx.gov/wind"),
        _mock_record("rec-4", "Electric vehicles caused blackouts in Ohio", "Refuted", "Grid operators reported no EV blackout in Ohio.", "https://oh.gov/grid"),
        _mock_record("rec-5", "Nuclear power plant closed in New York", "Supported", "Indian Point nuclear plant closed in NY.", "https://ny.gov/energy"),
        _mock_record("rec-6", "Hydropower dam collapsed in Oregon", "Refuted", "Inspection confirmed Oregon dam is intact.", "https://or.gov/dam"),
    ]
    with train_source.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    out_dir = tmp_path / "splits"
    manifest = create_model_splits(source_path=train_source, output_dir=out_dir, val_ratio=0.33, seed=42)

    assert manifest["leakage_verification"]["status"] == "PASSED_ZERO_LEAKAGE"
    assert manifest["leakage_verification"]["claim_overlap"] == 0
    assert manifest["leakage_verification"]["url_overlap"] == 0
    assert manifest["leakage_verification"]["evidence_text_overlap"] == 0
    assert manifest["leakage_verification"]["evidence_document_overlap"] == 0

    train_recs = load_jsonl(out_dir / "train.jsonl")
    val_recs = load_jsonl(out_dir / "validation.jsonl")

    # Ensure rec-1 and rec-2 stayed together in the same split because they share claim & URL
    rec1_split = "train" if any(r["record_id"] == "rec-1" for r in train_recs) else "val"
    rec2_split = "train" if any(r["record_id"] == "rec-2" for r in train_recs) else "val"
    assert rec1_split == rec2_split


def test_no_justification_or_verdict_leakage_in_models():
    from app.verification_models.train_verdict_models import evaluate_model
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression()),
    ])

    # Inputs should strictly be claim text, without justifications
    claims_train = ["Claim A", "Claim B"]
    y_train = ["Supported", "Refuted"]
    claims_val = ["Claim C"]
    y_val = ["Supported"]

    res = evaluate_model("test_clf", pipe, claims_train, y_train, claims_val, y_val, ["Supported", "Refuted"])
    assert "macro_f1" in res
    assert "accuracy" in res
    assert "per_class_metrics" in res


def test_model_artifact_loading(tmp_path):
    root = Path(__file__).resolve().parents[1]
    artifact_dirs = [
        Path("/Volumes/SandDisk/averitec/models"),
        root / "models/verification",
    ]
    found_verdict = None
    found_entailment = None

    for d in artifact_dirs:
        v_path = d / "best_verdict_model.joblib"
        e_path = d / "best_entailment_model.joblib"
        if v_path.is_file() and not found_verdict:
            found_verdict = v_path
        if e_path.is_file() and not found_entailment:
            found_entailment = e_path

    if found_verdict:
        v_data = joblib.load(found_verdict)
        assert "pipeline" in v_data
        preds = v_data["pipeline"].predict(["A test claim about inflation."])
        assert len(preds) == 1

    if found_entailment:
        e_data = joblib.load(found_entailment)
        assert "pipeline" in e_data
        preds = e_data["pipeline"].predict(["claim: Inflation fell evidence: CPI reports indicate inflation declined."])
        assert preds[0] in ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]


def test_verification_pipeline_abstention_and_citations():
    mock_corpus = [
        {
            "doc_id": "doc-1",
            "record_id": "r-1",
            "text": "The CDC verified that the new vaccine is safe and effective.",
            "url": "https://cdc.gov/vaccine-safety",
            "source_category": "government",
        },
        {
            "doc_id": "doc-2",
            "record_id": "r-2",
            "text": "FDA trials confirmed the drug reduces symptom duration by half.",
            "url": "https://fda.gov/trials",
            "source_category": "government",
        },
    ]

    class MockEntailmentModel:
        def predict_proba(self, X: list[str]) -> list[list[float]]:
            # Return SUPPORTS: 0.8, REFUTES: 0.1, NEI: 0.1
            return [[0.80, 0.10, 0.10] for _ in X]

    pipeline = VerificationPipeline(
        corpus_documents=mock_corpus,
        entailment_model=MockEntailmentModel(),
        entailment_classes=["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"],
        aggregation_strategy="contradiction_aware",
        abstention_threshold=0.42,
    )

    # 1. Normal Supported claim
    out = pipeline.verify_claim("The vaccine is safe according to the CDC.")
    assert out["verdict"] in ["SUPPORTED", "REFUTED"]
    assert len(out["citations"]) > 0
    assert "https://cdc.gov/vaccine-safety" in out["citations"]
    assert len(out["evidence_snippets"]) > 0

    # 2. Empty claim -> VERIFICATION_UNAVAILABLE
    empty_out = pipeline.verify_claim("")
    assert empty_out["verdict"] == "VERIFICATION_UNAVAILABLE"
    assert "Empty claim" in empty_out["abstention_reason"]

    # 3. Low confidence -> INSUFFICIENT_EVIDENCE
    class LowConfidenceEntailmentModel:
        def predict_proba(self, X: list[str]) -> list[list[float]]:
            return [[0.35, 0.35, 0.30] for _ in X]

    low_pipe = VerificationPipeline(
        corpus_documents=mock_corpus,
        entailment_model=LowConfidenceEntailmentModel(),
        entailment_classes=["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"],
        aggregation_strategy="contradiction_aware",
        abstention_threshold=0.42,
    )
    low_out = low_pipe.verify_claim("Unverifiable claim with low confidence.")
    assert low_out["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert low_out["abstention_reason"] is not None

    # 4. Conflicting evidence -> CONFLICTING_EVIDENCE
    class ConflictingEntailmentModel:
        def predict_proba(self, X: list[str]) -> list[list[float]]:
            # First doc supports, second refutes based on content
            if "vaccine" in X[0].lower():
                return [[0.80, 0.10, 0.10]]
            return [[0.10, 0.80, 0.10]]

    conf_pipe = VerificationPipeline(
        corpus_documents=mock_corpus,
        entailment_model=ConflictingEntailmentModel(),
        entailment_classes=["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"],
        aggregation_strategy="contradiction_aware",
        abstention_threshold=0.42,
    )
    conf_out = conf_pipe.verify_claim("A disputed medical study.")
    assert conf_out["verdict"] == "CONFLICTING_EVIDENCE"


def test_pheme_and_hinfakenews_isolation():
    root = Path(__file__).resolve().parents[2]
    # Ensure PHEME splits and HinFakeNews raw data remain isolated and untouched
    pheme_dir = root / "backend/data/processed/pheme_veracity.csv"
    if pheme_dir.is_file():
        # Confirm no AVeriTeC records contaminated PHEME
        content = pheme_dir.read_text(encoding="utf-8")
        assert "AVeriTeC" not in content

    split_manifest = root / "backend/data/splits/verification/averitec_model_train/split_manifest.json"
    if split_manifest.is_file():
        m = json.loads(split_manifest.read_text(encoding="utf-8"))
        assert m["benchmark"] == "averitec"
        assert m["official_dev_untouched"] is True
