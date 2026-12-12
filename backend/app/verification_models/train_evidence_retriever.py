"""Train and evaluate evidence retrieval models on AVeriTeC claims and evidence.

Compares BM25, TF-IDF cosine similarity, Dense (LSA/SVD) retrieval,
and Hybrid BM25+Dense retrieval on leakage-safe internal splits.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.averitec_utils import answer_records, load_jsonl
from app.verification_canonicalize import canonical_url

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data/splits/verification/averitec_model_train"
TRAIN_PATH = SPLIT_DIR / "train.jsonl"
VAL_PATH = SPLIT_DIR / "validation.jsonl"
REPORT_DIR = ROOT / "data/reports/verification"
REPORT_PATH = REPORT_DIR / "retrieval_model_comparison.json"
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
TOP_KS = (1, 3, 5, 10)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


class FastBM25:
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.doc_tokens = [tokenize(doc) for doc in corpus]
        self.doc_lens = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_len = sum(self.doc_lens) / max(1, self.corpus_size)

        self.df: Counter[str] = Counter()
        self.doc_freqs: list[Counter[str]] = []
        for tokens in self.doc_tokens:
            freq = Counter(tokens)
            self.doc_freqs.append(freq)
            for term in freq:
                self.df[term] += 1

        self.idf = {
            term: math.log(1 + (self.corpus_size - count + 0.5) / (count + 0.5))
            for term, count in self.df.items()
        }

    def score(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.corpus_size, dtype=np.float32)
        q_terms = [t for t in query_tokens if t in self.idf]
        if not q_terms:
            return scores

        for idx, freq in enumerate(self.doc_freqs):
            doc_len = self.doc_lens[idx]
            denom_part = self.k1 * (1 - self.b + self.b * (doc_len / max(1.0, self.avg_doc_len)))
            s = 0.0
            for term in q_terms:
                tf = freq.get(term, 0)
                if tf > 0:
                    idf = self.idf[term]
                    s += idf * (tf * (self.k1 + 1)) / (tf + denom_part)
            scores[idx] = s
        return scores


def compute_ndcg_at_k(hits_ranks: list[int | None], k: int = 10) -> float:
    # Binary relevance: target is hit at rank
    dcg = 0.0
    for r in hits_ranks:
        if r is not None and r <= k:
            dcg += 1.0 / math.log2(r + 1)
    # Ideal DCG: hit at rank 1
    idcg = 1.0 / math.log2(2.0)
    return float(round((dcg / idcg) / max(1, len(hits_ranks)), 6))


def build_evidence_corpus(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    corpus = []
    seen = set()
    for r in records:
        rec_id = str(r.get("record_id"))
        answers = answer_records(r)
        for a_idx, a in enumerate(answers):
            ans = a.get("answer")
            if not isinstance(ans, str) or not ans.strip():
                continue
            text = ans.strip()
            url = canonical_url(a.get("source_url") or a.get("cached_source_url"))
            key = f"{rec_id}|{a_idx}|{url}|{text[:100]}"
            if key in seen:
                continue
            seen.add(key)
            corpus.append({
                "doc_id": f"{rec_id}-ev-{a_idx}",
                "record_id": rec_id,
                "text": text,
                "url": url,
            })
    return corpus


def evaluate_retrievers(
    train_path: Path = TRAIN_PATH,
    val_path: Path = VAL_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)

    # 1. Build combined search index corpus from train + val evidence
    # Models are trained strictly on train evidence or unsupervised on train texts
    train_corpus = build_evidence_corpus(train_rows)
    val_corpus = build_evidence_corpus(val_rows)
    all_corpus = train_corpus + val_corpus
    all_texts = [d["text"] for d in all_corpus]

    # Map val_record_id -> set of target doc_ids in all_corpus
    val_targets: defaultdict[str, set[str]] = defaultdict(set)
    for d in val_corpus:
        val_targets[d["record_id"]].add(d["doc_id"])

    # Queries from val claims
    val_queries = []
    for r in val_rows:
        rec_id = str(r["record_id"])
        claim_text = str(r.get("claim", ""))
        questions = [str(q.get("question", "")).strip() for q in r.get("questions", []) if q.get("question")]
        combined_q = f"{claim_text} {' '.join(questions)}".strip()
        val_queries.append({"record_id": rec_id, "query": combined_q, "targets": val_targets.get(rec_id, set())})

    # Only evaluate queries that have at least one gold target in the corpus
    eval_queries = [q for q in val_queries if q["targets"]]

    # 2. Build Models
    bm25 = FastBM25(all_texts)

    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)
    # Fit TF-IDF on training texts only to prevent any vocabulary leakage
    train_texts = [d["text"] for d in train_corpus]
    tfidf.fit(train_texts)
    all_tfidf_matrix = tfidf.transform(all_texts)

    lsa = TruncatedSVD(n_components=128, random_state=42)
    train_tfidf_matrix = tfidf.transform(train_texts)
    lsa.fit(train_tfidf_matrix)
    all_dense_matrix = lsa.transform(all_tfidf_matrix)
    # Normalize dense vectors for cosine similarity
    dense_norms = np.linalg.norm(all_dense_matrix, axis=1, keepdims=True)
    all_dense_norm = np.where(dense_norms > 0, all_dense_matrix / np.maximum(dense_norms, 1e-12), 0.0)

    models_to_test = ["bm25", "tfidf_cosine", "dense_svd_cosine", "hybrid_bm25_dense"]
    comparisons = []

    for model_name in models_to_test:
        t_start = time.perf_counter()
        query_ranks: list[int | None] = []

        for q_item in eval_queries:
            q_text = q_item["query"]
            targets = q_item["targets"]

            if model_name == "bm25":
                q_tokens = tokenize(q_text)
                scores = bm25.score(q_tokens)
            elif model_name == "tfidf_cosine":
                q_vec = tfidf.transform([q_text])
                scores = cosine_similarity(q_vec, all_tfidf_matrix)[0]
            elif model_name == "dense_svd_cosine":
                q_vec = tfidf.transform([q_text])
                q_dense = lsa.transform(q_vec)
                q_norm = np.linalg.norm(q_dense)
                q_dense_norm = q_dense / max(q_norm, 1e-12)
                scores = np.dot(all_dense_norm, q_dense_norm.T).flatten()
            elif model_name == "hybrid_bm25_dense":
                q_tokens = tokenize(q_text)
                bm25_raw = bm25.score(q_tokens)
                max_bm25 = float(np.max(bm25_raw)) if np.max(bm25_raw) > 0 else 1.0
                norm_bm25 = bm25_raw / max_bm25

                q_vec = tfidf.transform([q_text])
                q_dense = lsa.transform(q_vec)
                q_norm = np.linalg.norm(q_dense)
                q_dense_norm = q_dense / max(q_norm, 1e-12)
                dense_scores = np.dot(all_dense_norm, q_dense_norm.T).flatten()

                scores = 0.6 * norm_bm25 + 0.4 * dense_scores

            # Top 10 indices
            top_indices = np.argsort(-scores)[:10]
            rank_found = None
            for r_idx, doc_idx in enumerate(top_indices, 1):
                if all_corpus[doc_idx]["doc_id"] in targets:
                    rank_found = r_idx
                    break
            query_ranks.append(rank_found)

        eval_duration = round(time.perf_counter() - t_start, 4)
        n_queries = len(query_ranks)

        recalls = {}
        for k in TOP_KS:
            hits = sum(bool(r is not None and r <= k) for r in query_ranks)
            recalls[f"recall_at_{k}"] = round(hits / max(1, n_queries), 6)

        mrr = round(sum((1.0 / r) if r is not None else 0.0 for r in query_ranks) / max(1, n_queries), 6)
        hit_rate = round(sum(bool(r is not None) for r in query_ranks) / max(1, n_queries), 6)
        ndcg = compute_ndcg_at_k(query_ranks, k=10)

        comparisons.append({
            "model_name": model_name,
            "query_count": n_queries,
            "corpus_size": len(all_corpus),
            **recalls,
            "mrr": mrr,
            "ndcg_at_10": ndcg,
            "evidence_hit_rate": hit_rate,
            "evaluation_duration_seconds": eval_duration,
            "avg_latency_ms": round((eval_duration / max(1, n_queries)) * 1000, 3),
        })

    comparisons.sort(key=lambda x: x["recall_at_10"], reverse=True)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmark": "averitec",
        "task": "evidence_retrieval",
        "primary_selection_metric": "recall_at_10",
        "eval_query_count": len(eval_queries),
        "corpus_document_count": len(all_corpus),
        "train_corpus_count": len(train_corpus),
        "validation_corpus_count": len(val_corpus),
        "best_retriever": comparisons[0],
        "all_retrievers_ranked": comparisons,
        "dense_neural_bi_encoder": {
            "status": "PyTorch/Transformers not installed in current environment; dense LSA/SVD evaluated",
            "candidate_architecture": "bge-small-en-v1.5 / all-MiniLM-L6-v2 Bi-Encoder",
            "loss_function": "MultipleNegativesRankingLoss",
        },
        "license": "CC-BY-NC-4.0",
        "official_dev_untouched": True,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = evaluate_retrievers()
    print(f"Retrieval evaluation complete! Best: {rep['best_retriever']['model_name']} (Recall@10: {rep['best_retriever']['recall_at_10']}, MRR: {rep['best_retriever']['mrr']})")
