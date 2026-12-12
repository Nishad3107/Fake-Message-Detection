"""Train, tune, and evaluate claim-evidence entailment models.

Classifies claim-evidence relations into SUPPORTS, REFUTES, and NOT_ENOUGH_INFO.
Evaluates classical baselines and records transformer NLI candidates.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.averitec_utils import answer_records, load_jsonl

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data/splits/verification/averitec_model_train"
TRAIN_PATH = SPLIT_DIR / "train.jsonl"
VAL_PATH = SPLIT_DIR / "validation.jsonl"
REPORT_DIR = ROOT / "data/reports/verification"
REPORT_PATH = REPORT_DIR / "entailment_model_comparison.json"
EXTERNAL_MODEL_DIR = Path("/Volumes/SandDisk/averitec/models")
LOCAL_MODEL_DIR = ROOT / "models/verification"
SEED = 42
CLASSES = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]


def compute_brier_score(y_true_indices: np.ndarray, y_prob: np.ndarray) -> float:
    n_classes = y_prob.shape[1]
    one_hot = np.eye(n_classes)[y_true_indices]
    return float(np.mean(np.sum((y_prob - one_hot) ** 2, axis=1)))


def compute_ece(y_true_indices: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = predictions == y_true_indices

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(y_true_indices)

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        bin_size = np.sum(in_bin)
        if bin_size > 0:
            bin_acc = np.mean(accuracies[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            ece += (bin_size / total) * abs(bin_acc - bin_conf)

    return float(round(ece, 6))


def build_entailment_dataset(records: list[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    pairs = []
    rng = random.Random(seed)

    all_answers = []
    for r in records:
        for a in answer_records(r):
            ans = a.get("answer")
            if isinstance(ans, str) and ans.strip():
                all_answers.append({
                    "record_id": str(r["record_id"]),
                    "text": ans.strip(),
                    "source_medium": a.get("source_medium") or "unknown",
                })

    for r in records:
        rec_id = str(r["record_id"])
        claim = str(r.get("claim", ""))
        label = str(r.get("label", ""))
        claim_types = r.get("claim_types") or ["General"]
        claim_type = claim_types[0]

        answers = [a for a in answer_records(r) if isinstance(a.get("answer"), str) and a.get("answer", "").strip()]
        for a in answers:
            ev_text = a["answer"].strip()
            source_medium = a.get("source_medium") or "unknown"
            if label == "Supported":
                pairs.append({
                    "claim": claim,
                    "evidence": ev_text,
                    "label": "SUPPORTS",
                    "claim_type": claim_type,
                    "source_category": source_medium,
                    "evidence_length": len(ev_text),
                })
            elif label == "Refuted":
                pairs.append({
                    "claim": claim,
                    "evidence": ev_text,
                    "label": "REFUTES",
                    "claim_type": claim_type,
                    "source_category": source_medium,
                    "evidence_length": len(ev_text),
                })

        # Add NOT_ENOUGH_INFO hard negative from another record in the same split
        if all_answers and answers:
            # Pick an answer from another record
            unrelated = [ans for ans in all_answers if ans["record_id"] != rec_id]
            if unrelated:
                sample_unrelated = rng.choice(unrelated)
                pairs.append({
                    "claim": claim,
                    "evidence": sample_unrelated["text"],
                    "label": "NOT_ENOUGH_INFO",
                    "claim_type": claim_type,
                    "source_category": sample_unrelated["source_medium"],
                    "evidence_length": len(sample_unrelated["text"]),
                })

    return pairs


def train_and_evaluate_entailment(
    train_path: Path = TRAIN_PATH,
    val_path: Path = VAL_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    train_records = load_jsonl(train_path)
    val_records = load_jsonl(val_path)

    train_pairs = build_entailment_dataset(train_records, seed=SEED)
    val_pairs = build_entailment_dataset(val_records, seed=SEED + 1)

    def pair_text(p: dict[str, Any]) -> str:
        return f"claim: {p['claim']} evidence: {p['evidence']}"

    X_train = [pair_text(p) for p in train_pairs]
    y_train = [p["label"] for p in train_pairs]
    X_val = [pair_text(p) for p in val_pairs]
    y_val = [p["label"] for p in val_pairs]

    models = {
        "tfidf_logreg_entailment": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]),
        "tfidf_fusion_logreg": Pipeline([
            ("fusion", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=10000, sublinear_tf=True)),
            ])),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]),
        "tfidf_linearsvc_calibrated": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=SEED), cv=3)),
        ]),
    }

    results = []
    trained_pipelines = {}
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y_val_idx = np.array([class_to_idx[y] for y in y_val])

    for name, pipe in models.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_time = round(time.perf_counter() - t0, 4)

        t1 = time.perf_counter()
        y_pred = pipe.predict(X_val)
        y_prob = pipe.predict_proba(X_val)
        infer_time = round(time.perf_counter() - t1, 4)

        macro_f1 = float(round(f1_score(y_val, y_pred, average="macro", labels=CLASSES), 6))
        acc = float(round(accuracy_score(y_val, y_pred), 6))
        balanced_acc = float(round(balanced_accuracy_score(y_val, y_pred), 6))
        cm = confusion_matrix(y_val, y_pred, labels=CLASSES).tolist()
        brier = compute_brier_score(y_val_idx, y_prob)
        ece = compute_ece(y_val_idx, y_prob)
        loss = float(round(log_loss(y_val_idx, y_prob, labels=list(range(len(CLASSES)))), 6))
        rep_dict = classification_report(y_val, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
        per_class = {c: {k: round(v, 6) for k, v in rep_dict[c].items()} for c in CLASSES}

        results.append({
            "model_name": name,
            "macro_f1": macro_f1,
            "accuracy": acc,
            "balanced_accuracy": balanced_acc,
            "log_loss": loss,
            "brier_score": round(brier, 6),
            "expected_calibration_error": ece,
            "per_class_metrics": per_class,
            "confusion_matrix": cm,
            "training_duration_seconds": train_time,
            "inference_duration_seconds": infer_time,
        })
        trained_pipelines[name] = (pipe, y_pred)

    results.sort(key=lambda r: r["macro_f1"], reverse=True)
    best_model_name = results[0]["model_name"]
    best_pipe, best_y_pred = trained_pipelines[best_model_name]

    # Performance breakdowns for the best model
    by_length: defaultdict[str, list[bool]] = defaultdict(list)
    by_claim_type: defaultdict[str, list[bool]] = defaultdict(list)
    by_source_category: defaultdict[str, list[bool]] = defaultdict(list)

    for i, p in enumerate(val_pairs):
        correct = bool(best_y_pred[i] == y_val[i])
        el = p["evidence_length"]
        len_bucket = "short (<100)" if el < 100 else ("medium (100-300)" if el <= 300 else "long (>300)")
        by_length[len_bucket].append(correct)
        by_claim_type[p["claim_type"]].append(correct)
        by_source_category[p["source_category"]].append(correct)

    breakdown_len = {k: {"count": len(v), "accuracy": round(sum(v) / max(1, len(v)), 4)} for k, v in sorted(by_length.items())}
    breakdown_ct = {k: {"count": len(v), "accuracy": round(sum(v) / max(1, len(v)), 4)} for k, v in sorted(by_claim_type.items())}
    breakdown_sc = {k: {"count": len(v), "accuracy": round(sum(v) / max(1, len(v)), 4)} for k, v in sorted(by_source_category.items())}

    save_dir = EXTERNAL_MODEL_DIR if EXTERNAL_MODEL_DIR.exists() and os.access(EXTERNAL_MODEL_DIR, os.W_OK) else LOCAL_MODEL_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = save_dir / "best_entailment_model.joblib"
    joblib.dump({"pipeline": best_pipe, "classes": CLASSES, "model_name": best_model_name}, artifact_path)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmark": "averitec",
        "task": "claim_evidence_entailment",
        "primary_selection_metric": "macro_f1",
        "train_pair_count": len(train_pairs),
        "validation_pair_count": len(val_pairs),
        "classes": CLASSES,
        "best_model": {
            **results[0],
            "artifact_path": str(artifact_path),
            "performance_by_evidence_length": breakdown_len,
            "performance_by_claim_type": breakdown_ct,
            "performance_by_source_category": breakdown_sc,
        },
        "all_models_ranked": results,
        "nli_transformer_specification": {
            "family": "microsoft/deberta-v3-base / roberta-large-mnli",
            "status": "PyTorch/Transformers not installed in current environment; classical baseline trained",
            "task": "3-class Natural Language Inference (SUPPORTS/REFUTES/NEI)",
        },
        "license": "CC-BY-NC-4.0",
        "official_dev_untouched": True,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = train_and_evaluate_entailment()
    print(f"Entailment evaluation complete! Best: {rep['best_model']['model_name']} (Macro F1: {rep['best_model']['macro_f1']}, Acc: {rep['best_model']['accuracy']})")
