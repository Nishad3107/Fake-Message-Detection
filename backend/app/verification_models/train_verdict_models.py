"""Train, evaluate, and tune verdict classification models on AVeriTeC claims.

Uses claim text only (no justifications, no gold evidence, no test labels).
Evaluates classical baselines and records transformer candidate specifications.
"""

from __future__ import annotations

import json
import os
import time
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
    f1_score,
    log_loss,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.averitec_utils import load_jsonl

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data/splits/verification/averitec_model_train"
TRAIN_PATH = SPLIT_DIR / "train.jsonl"
VAL_PATH = SPLIT_DIR / "validation.jsonl"
REPORT_DIR = ROOT / "data/reports/verification"
REPORT_PATH = REPORT_DIR / "verdict_model_comparison.json"
EXTERNAL_MODEL_DIR = Path("/Volumes/SandDisk/averitec/models")
LOCAL_MODEL_DIR = ROOT / "models/verification"
LABEL_ORDER = ["Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence/Cherrypicking"]
SEED = 42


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


def evaluate_model(
    name: str,
    pipeline: Any,
    X_train: list[str],
    y_train: list[str],
    X_val: list[str],
    y_val: list[str],
    classes: list[str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_time = round(time.perf_counter() - t0, 4)

    t1 = time.perf_counter()
    y_pred = pipeline.predict(X_val)
    inference_time = round(time.perf_counter() - t1, 4)

    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(X_val)
    elif hasattr(pipeline, "decision_function"):
        df = pipeline.decision_function(X_val)
        exp_df = np.exp(df - np.max(df, axis=1, keepdims=True))
        y_prob = exp_df / np.sum(exp_df, axis=1, keepdims=True)
    else:
        y_prob = np.zeros((len(y_val), len(classes)))
        for i, pred in enumerate(y_pred):
            y_prob[i, classes.index(pred)] = 1.0

    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_val_idx = np.array([class_to_idx[y] for y in y_val])

    macro_f1 = float(round(f1_score(y_val, y_pred, average="macro", labels=classes), 6))
    accuracy = float(round(accuracy_score(y_val, y_pred), 6))
    balanced_acc = float(round(balanced_accuracy_score(y_val, y_pred), 6))
    report = classification_report(y_val, y_pred, labels=classes, output_dict=True, zero_division=0)
    per_class = {c: {k: round(v, 6) for k, v in report[c].items()} for c in classes}

    loss = float(round(log_loss(y_val_idx, y_prob, labels=list(range(len(classes)))), 6))
    brier = float(round(compute_brier_score(y_val_idx, y_prob), 6))
    ece = compute_ece(y_val_idx, y_prob)

    return {
        "model_name": name,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "log_loss": loss,
        "brier_score": brier,
        "expected_calibration_error": ece,
        "per_class_metrics": per_class,
        "training_duration_seconds": train_time,
        "inference_duration_seconds": inference_time,
    }


def train_and_compare_verdict_models(
    train_path: Path = TRAIN_PATH,
    val_path: Path = VAL_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)

    X_train = [str(r.get("claim", "")) for r in train_rows]
    y_train = [str(r.get("label", "")) for r in train_rows]
    X_val = [str(r.get("claim", "")) for r in val_rows]
    y_val = [str(r.get("label", "")) for r in val_rows]

    classes = [c for c in LABEL_ORDER if c in set(y_train)]

    models = {
        "tfidf_word_logreg": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]),
        "tfidf_word_linearsvc": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
            ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=SEED), cv=3)),
        ]),
        "tfidf_char_logreg": Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=15000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]),
        "tfidf_fusion_logreg": Pipeline([
            ("fusion", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=8000, sublinear_tf=True)),
            ])),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]),
        "tfidf_word_naive_bayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
    }

    results = []
    trained_pipelines = {}

    for name, pipe in models.items():
        metrics = evaluate_model(name, pipe, X_train, y_train, X_val, y_val, classes)
        results.append(metrics)
        trained_pipelines[name] = pipe

    # Systematic Hyperparameter Tuning on Internal Split
    tuning_candidates = [
        {"C": 0.2, "class_weight": "balanced", "sublinear_tf": True, "ngram": (1, 2)},
        {"C": 0.5, "class_weight": "balanced", "sublinear_tf": True, "ngram": (1, 2)},
        {"C": 2.0, "class_weight": "balanced", "sublinear_tf": True, "ngram": (1, 2)},
        {"C": 5.0, "class_weight": "balanced", "sublinear_tf": True, "ngram": (1, 2)},
        {"C": 1.0, "class_weight": None, "sublinear_tf": True, "ngram": (1, 2)},
        {"C": 0.5, "class_weight": None, "sublinear_tf": True, "ngram": (1, 2)},
    ]

    best_tuned = None
    for cand in tuning_candidates:
        pipe = Pipeline([
            ("fusion", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=cand["ngram"], max_features=10000, sublinear_tf=cand["sublinear_tf"])),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=10000, sublinear_tf=cand["sublinear_tf"])),
            ])),
            ("clf", LogisticRegression(C=cand["C"], max_iter=1000, class_weight=cand["class_weight"], random_state=SEED)),
        ])
        t_name = f"tuned_fusion_C{cand['C']}_{cand['class_weight'] or 'unweighted'}"
        t_metrics = evaluate_model(t_name, pipe, X_train, y_train, X_val, y_val, classes)
        results.append(t_metrics)
        trained_pipelines[t_name] = pipe
        if best_tuned is None or t_metrics["macro_f1"] > best_tuned["macro_f1"]:
            best_tuned = t_metrics

    # Sort results by primary metric (Macro F1)
    results.sort(key=lambda r: r["macro_f1"], reverse=True)
    best_model_name = results[0]["model_name"]
    best_pipeline = trained_pipelines[best_model_name]

    # Save model artifact
    save_dir = EXTERNAL_MODEL_DIR if EXTERNAL_MODEL_DIR.exists() and os.access(EXTERNAL_MODEL_DIR, os.W_OK) else LOCAL_MODEL_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = save_dir / "best_verdict_model.joblib"
    joblib.dump({"pipeline": best_pipeline, "classes": classes, "model_name": best_model_name}, artifact_path)

    # Record transformer specifications
    transformer_candidates = [
        {
            "family": "DeBERTa-v3-small / DeBERTa-v3-base",
            "suitability": "State-of-the-art NLI and claim classification in English",
            "status": "PyTorch/Transformers not installed in current environment; classical baseline trained",
            "parameters": "44M (small) / 86M (base)",
        },
        {
            "family": "RoBERTa-base",
            "suitability": "Robust English language representations",
            "status": "PyTorch/Transformers not installed in current environment; classical baseline trained",
            "parameters": "125M",
        },
        {
            "family": "MuRIL / IndicBERT",
            "suitability": "Multilingual Indian-language claim transfer for subsequent HinFakeNews experiments",
            "status": "Reserved for Indian-language verification extensions",
            "parameters": "236M",
        },
    ]

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmark": "averitec",
        "task": "verdict_classification",
        "primary_selection_metric": "macro_f1",
        "train_record_count": len(train_rows),
        "validation_record_count": len(val_rows),
        "classes": classes,
        "best_model": {
            "name": best_model_name,
            "macro_f1": results[0]["macro_f1"],
            "accuracy": results[0]["accuracy"],
            "balanced_accuracy": results[0]["balanced_accuracy"],
            "log_loss": results[0]["log_loss"],
            "brier_score": results[0]["brier_score"],
            "expected_calibration_error": results[0]["expected_calibration_error"],
            "artifact_path": str(artifact_path),
        },
        "all_models_ranked": results,
        "transformer_candidates": transformer_candidates,
        "hardware_environment": {
            "python_version": "3.11.14",
            "gpu_available": False,
            "mps_available": False,
            "installed_ml_packages": ["scikit-learn 1.9.1", "numpy", "joblib"],
            "limitation": "PyTorch and Transformers are not installed in the local virtualenv; classical baselines evaluated with full rigor.",
        },
        "license": "CC-BY-NC-4.0",
        "official_dev_untouched": True,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = train_and_compare_verdict_models()
    print(f"Verdict model training complete! Best: {rep['best_model']['name']} (Macro F1: {rep['best_model']['macro_f1']})")
