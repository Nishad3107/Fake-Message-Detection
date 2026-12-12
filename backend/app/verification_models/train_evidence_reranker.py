"""Train and evaluate evidence rerankers for claim verification.

Compares token overlap, TF-IDF cosine similarity, entity/date-aware reranking,
and hybrid scoring on top candidates from initial retrieval.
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.averitec_utils import answer_records, load_jsonl
from app.claim_extraction import extract_claims
from app.verification_canonicalize import canonical_url
from app.verification_input import VerificationInput

ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data/splits/verification/averitec_model_train"
TRAIN_PATH = SPLIT_DIR / "train.jsonl"
VAL_PATH = SPLIT_DIR / "validation.jsonl"
REPORT_DIR = ROOT / "data/reports/verification"
REPORT_PATH = REPORT_DIR / "reranker_comparison.json"
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
YEAR_RE = re.compile(r"\b(19\d\d|20\d\d)\b")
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


def build_evidence_corpus(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    corpus = []
    seen = set()
    for r in records:
        rec_id = str(r.get("record_id"))
        for a_idx, a in enumerate(answer_records(r)):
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


def compute_ndcg_at_k(ranks: list[int | None], k: int = 10) -> float:
    dcg = sum((1.0 / math.log2(r + 1)) for r in ranks if r is not None and r <= k)
    idcg = 1.0 / math.log2(2.0)
    return float(round((dcg / idcg) / max(1, len(ranks)), 6))


def evaluate_rerankers(
    train_path: Path = TRAIN_PATH,
    val_path: Path = VAL_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)

    train_corpus = build_evidence_corpus(train_rows)
    val_corpus = build_evidence_corpus(val_rows)
    all_corpus = train_corpus + val_corpus
    all_texts = [d["text"] for d in all_corpus]

    val_targets: defaultdict[str, set[str]] = defaultdict(set)
    for d in val_corpus:
        val_targets[d["record_id"]].add(d["doc_id"])

    # Initial BM25 retriever to get candidate pool of top 25 per query
    bm25 = FastBM25(all_texts)

    # TF-IDF fit strictly on training corpus
    tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)
    tfidf.fit([d["text"] for d in train_corpus])
    all_tfidf = tfidf.transform(all_texts)

    # Prepare queries and candidates
    queries_data = []
    for r in val_rows:
        rec_id = str(r["record_id"])
        targets = val_targets.get(rec_id, set())
        if not targets:
            continue
        claim = str(r.get("claim", ""))
        questions = [str(q.get("question", "")).strip() for q in r.get("questions", []) if q.get("question")]
        q_full = f"{claim} {' '.join(questions)}".strip()

        # Extract features for entity/date matching
        res = extract_claims(VerificationInput(input_type="plain_text", text=claim))
        c_obj = res.claims[0].model_dump() if res.claims else {}
        entities = [e.casefold() for e in c_obj.get("entities", []) if len(e) >= 3]
        years = YEAR_RE.findall(claim)

        # Get initial top 25 candidates
        scores = bm25.score(tokenize(q_full))
        top_25_idx = np.argsort(-scores)[:25].tolist()
        candidates = []
        max_s = float(np.max(scores)) if np.max(scores) > 0 else 1.0
        for idx in top_25_idx:
            candidates.append({
                "doc_idx": idx,
                "doc_id": all_corpus[idx]["doc_id"],
                "text": all_corpus[idx]["text"],
                "initial_bm25_score": float(scores[idx]),
                "norm_bm25_score": float(scores[idx] / max_s),
            })

        claim_types = r.get("claim_types") or ["General"]
        queries_data.append({
            "record_id": rec_id,
            "claim": claim,
            "query": q_full,
            "claim_type": claim_types[0],
            "entities": entities,
            "years": years,
            "targets": targets,
            "candidates": candidates,
        })

    reranker_names = ["initial_bm25_baseline", "token_overlap_reranker", "tfidf_similarity_reranker", "entity_date_aware_reranker", "hybrid_reranker"]
    all_results = []

    for name in reranker_names:
        t0 = time.perf_counter()
        ranks: list[int | None] = []
        by_type: defaultdict[str, list[int | None]] = defaultdict(list)

        for q_item in queries_data:
            cands = q_item["candidates"]
            targets = q_item["targets"]
            claim_tokens = set(tokenize(q_item["claim"]))

            if name == "initial_bm25_baseline":
                sorted_cands = sorted(cands, key=lambda c: c["initial_bm25_score"], reverse=True)
            elif name == "token_overlap_reranker":
                def overlap_score(c: dict[str, Any]) -> float:
                    d_tokens = set(tokenize(c["text"]))
                    inter = len(claim_tokens & d_tokens)
                    union = len(claim_tokens | d_tokens)
                    return inter / max(1, union)
                sorted_cands = sorted(cands, key=overlap_score, reverse=True)
            elif name == "tfidf_similarity_reranker":
                q_vec = tfidf.transform([q_item["query"]])
                c_indices = [c["doc_idx"] for c in cands]
                c_matrix = all_tfidf[c_indices]
                sims = cosine_similarity(q_vec, c_matrix)[0]
                for c, s in zip(cands, sims):
                    c["tfidf_sim"] = float(s)
                sorted_cands = sorted(cands, key=lambda c: c.get("tfidf_sim", 0.0), reverse=True)
            elif name == "entity_date_aware_reranker":
                def entity_date_score(c: dict[str, Any]) -> float:
                    text_lower = c["text"].casefold()
                    ent_matches = sum(bool(e in text_lower) for e in q_item["entities"])
                    year_matches = sum(bool(y in text_lower) for y in q_item["years"])
                    return c["norm_bm25_score"] + 0.3 * ent_matches + 0.2 * year_matches
                sorted_cands = sorted(cands, key=entity_date_score, reverse=True)
            elif name == "hybrid_reranker":
                q_vec = tfidf.transform([q_item["query"]])
                c_indices = [c["doc_idx"] for c in cands]
                c_matrix = all_tfidf[c_indices]
                sims = cosine_similarity(q_vec, c_matrix)[0]
                def hybrid_score(c: dict[str, Any], sim: float) -> float:
                    text_lower = c["text"].casefold()
                    d_tokens = set(tokenize(c["text"]))
                    jaccard = len(claim_tokens & d_tokens) / max(1, len(claim_tokens | d_tokens))
                    ent_matches = sum(bool(e in text_lower) for e in q_item["entities"])
                    year_matches = sum(bool(y in text_lower) for y in q_item["years"])
                    return 0.45 * c["norm_bm25_score"] + 0.25 * float(sim) + 0.15 * jaccard + 0.15 * min(1.0, 0.5 * ent_matches + 0.5 * year_matches)
                sorted_cands = sorted(cands, key=lambda c: hybrid_score(c, sims[cands.index(c)]), reverse=True)

            found_rank = None
            for r_idx, c in enumerate(sorted_cands[:10], 1):
                if c["doc_id"] in targets:
                    found_rank = r_idx
                    break
            ranks.append(found_rank)
            by_type[q_item["claim_type"]].append(found_rank)

        runtime = round(time.perf_counter() - t0, 4)
        n_q = len(ranks)

        recalls = {f"recall_at_{k}": round(sum(bool(r and r <= k) for r in ranks) / max(1, n_q), 6) for k in TOP_KS}
        mrr = round(sum((1.0 / r) if r else 0.0 for r in ranks) / max(1, n_q), 6)
        hit_rate = round(sum(bool(r) for r in ranks) / max(1, n_q), 6)
        ndcg = compute_ndcg_at_k(ranks, k=10)

        per_type_metrics = {}
        for c_type, t_ranks in sorted(by_type.items()):
            n_t = len(t_ranks)
            per_type_metrics[c_type] = {
                "count": n_t,
                "recall_at_1": round(sum(bool(r and r <= 1) for r in t_ranks) / max(1, n_t), 4),
                "recall_at_5": round(sum(bool(r and r <= 5) for r in t_ranks) / max(1, n_t), 4),
                "mrr": round(sum((1.0 / r) if r else 0.0 for r in t_ranks) / max(1, n_t), 4),
            }

        all_results.append({
            "reranker_name": name,
            "query_count": n_q,
            **recalls,
            "mrr": mrr,
            "ndcg_at_10": ndcg,
            "evidence_hit_rate": hit_rate,
            "per_claim_type_results": per_type_metrics,
            "runtime_seconds": runtime,
        })

    all_results.sort(key=lambda r: (r["recall_at_10"], r["mrr"]), reverse=True)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmark": "averitec",
        "task": "evidence_reranking",
        "primary_selection_metric": "recall_at_10",
        "eval_query_count": len(queries_data),
        "best_reranker": all_results[0],
        "all_rerankers_ranked": all_results,
        "cross_encoder_specification": {
            "family": "cross-encoder/ms-marco-MiniLM-L-6-v2 / BAAI/bge-reranker-base",
            "status": "PyTorch/Transformers not installed in current environment; feature-based rerankers compared",
            "mechanism": "Joint claim-evidence token cross-attention",
        },
        "license": "CC-BY-NC-4.0",
        "official_dev_untouched": True,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = evaluate_rerankers()
    print(f"Reranker evaluation complete! Best: {rep['best_reranker']['reranker_name']} (Recall@10: {rep['best_reranker']['recall_at_10']}, MRR: {rep['best_reranker']['mrr']})")
