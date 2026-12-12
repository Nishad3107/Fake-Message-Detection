"""Evaluate BM25 against the official AVeriTeC development store locally.

The SQLite FTS5 index is created on SandDisk and is never copied into the
repository. This evaluator uses only claim text, questions, and extracted
metadata; it never uses labels, justifications, or live URLs.
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from app.averitec_utils import answer_records, evidence_urls, load_jsonl
from app.claim_extraction import extract_claims
from app.run_averitec_internal_retrieval import _queries
from app.verification_input import VerificationInput

ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path("/Volumes/SandDisk/averitec/processed_dev_corpus/evidence_chunks.jsonl")
INDEX = Path("/Volumes/SandDisk/averitec/averitec_dev_bm25.sqlite")
CLAIMS = ROOT / "data/processed/verification/averitec/dev.jsonl"
REPORT_ROOT = ROOT / "data/reports/verification"
RESULTS = REPORT_ROOT / "averitec_dev_bm25_results.json"
CSV_RESULTS = REPORT_ROOT / "averitec_dev_bm25_results.csv"
FAILURES = REPORT_ROOT / "averitec_dev_bm25_failures.json"
COVERAGE = REPORT_ROOT / "averitec_dev_evidence_coverage.json"
COMPARISON = REPORT_ROOT / "averitec_retrieval_comparison.json"
LABEL = "AVeriTeC development knowledge-store benchmark — not live-web performance and not approved for commercial deployment."
TOKEN_RE = re.compile(r"\w+", re.UNICODE)
TRACKING_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src"}


def canonical_url(value: str | None) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    p = urlsplit(value.strip())
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if k.casefold() not in TRACKING_KEYS and not k.casefold().startswith("utm_")]
    return urlunsplit((p.scheme.casefold(), p.netloc.casefold(), p.path, urlencode(q), ""))


def norm_text(value: str) -> str:
    return " ".join(value.casefold().split())


def build_index(corpus: Path = CORPUS, index: Path = INDEX) -> dict[str, Any]:
    if not corpus.is_file():
        raise FileNotFoundError(f"SandDisk corpus not found: {corpus}")
    if index.exists():
        raise FileExistsError(f"Refusing to overwrite existing BM25 index: {index}")
    index.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    con = sqlite3.connect(index)
    try:
        con.execute("PRAGMA journal_mode=OFF")
        con.execute("PRAGMA synchronous=OFF")
        con.execute("CREATE VIRTUAL TABLE chunks USING fts5(chunk_id UNINDEXED, document_id UNINDEXED, title, text, url UNINDEXED, language UNINDEXED, source_category UNINDEXED)")
        count = 0
        with corpus.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                con.execute("INSERT INTO chunks(chunk_id, document_id, title, text, url, language, source_category) VALUES (?, ?, ?, ?, ?, ?, ?)", (item["chunk_id"], item["document_id"], item.get("title") or "", item["text"], item.get("url"), item.get("language") or "unknown", item.get("source_category") or "unknown"))
                count += 1
                if count % 5000 == 0:
                    con.commit()
        con.commit()
    finally:
        con.close()
    return {"index_path": str(index), "corpus_path": str(corpus), "chunk_count": count, "runtime_seconds": round(time.perf_counter() - started, 3)}


def _query_string(query: str) -> str:
    terms = TOKEN_RE.findall(query.casefold())
    return " OR ".join('"' + term.replace('"', '') + '"' for term in terms if term)


def _gold(row: dict[str, Any]) -> tuple[set[str], set[str]]:
    urls = {canonical_url(u) for u in evidence_urls(row)} - {None}
    texts = {norm_text(a.get("answer", "")) for a in answer_records(row) if isinstance(a.get("answer"), str) and a.get("answer", "").strip()}
    return urls, texts


def _features(row: dict[str, Any]) -> dict[str, Any]:
    result = extract_claims(VerificationInput(input_type="plain_text", text=str(row.get("claim", ""))))
    claim = result.claims[0].model_dump() if result.claims else {}
    return {"entities": claim.get("entities", []), "location": row.get("location"), "claim_date": row.get("claim_date"), "questions": [str(q.get("question")).strip() for q in row.get("questions", []) if isinstance(q.get("question"), str) and q.get("question").strip()]}


def _retrieve(con: sqlite3.Connection, query: str, top_k: int = 10) -> list[dict[str, Any]]:
    match = _query_string(query)
    if not match:
        return []
    rows = con.execute("SELECT chunk_id, document_id, title, text, url, language, source_category, bm25(chunks) AS score FROM chunks WHERE chunks MATCH ? ORDER BY score LIMIT ?", (match, top_k)).fetchall()
    return [{"chunk_id": r[0], "document_id": r[1], "title": r[2], "text": r[3], "url": r[4], "language": r[5], "source_category": r[6], "retrieval_score": float(-r[7])} for r in rows]


def _metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    n = len(results)
    if not n:
        return {f"recall_at_{k}": 0.0 for k in (1, 3, 5, 10)} | {"mrr": 0.0, "evidence_hit_rate": 0.0}
    out: dict[str, float] = {}
    for k in (1, 3, 5, 10):
        out[f"recall_at_{k}"] = round(sum(bool(x["hit_rank"] and x["hit_rank"] <= k) for x in results) / n, 6)
    out["mrr"] = round(sum((1 / x["hit_rank"]) if x["hit_rank"] else 0 for x in results) / n, 6)
    out["evidence_hit_rate"] = round(sum(bool(x["hit_rank"]) for x in results) / n, 6)
    return out


def run(*, corpus: Path = CORPUS, index: Path = INDEX, claims: Path = CLAIMS) -> dict[str, Any]:
    rows = load_jsonl(claims)
    build = build_index(corpus, index)
    con = sqlite3.connect(index)
    try:
        url_total = text_total = matched_url = matched_text = 0
        coverage_rows=[]
        for row in rows:
            urls, texts = _gold(row); url_total += len(urls); text_total += len(texts)
            url_hits=sum(con.execute("SELECT 1 FROM chunks WHERE url=? LIMIT 1", (u,)).fetchone() is not None for u in urls)
            text_hits=0
            for t in texts:
                terms=TOKEN_RE.findall(t)[:12]
                if len(terms) >= 3:
                    q=' AND '.join('"'+x.replace('"','')+'"' for x in terms)
                    if con.execute("SELECT 1 FROM chunks WHERE chunks MATCH ? LIMIT 1", (q,)).fetchone() is not None: text_hits += 1
            matched_url += url_hits; matched_text += text_hits
            coverage_rows.append({"record_id":row.get("record_id"),"gold_url_count":len(urls),"matched_url_count":url_hits,"gold_text_count":len(texts),"matched_text_count":text_hits})
        COVERAGE.parent.mkdir(parents=True, exist_ok=True)
        coverage={"benchmark":"averitec","corpus_mode":"official_development_knowledge_store","result_label":LABEL,"claim_count":len(rows),"claims_with_any_gold_evidence":sum(bool(x["gold_url_count"] or x["gold_text_count"]) for x in coverage_rows),"url_match_rate":round(matched_url/max(1,url_total),6),"evidence_text_match_rate":round(matched_text/max(1,text_total),6),"gold_url_count":url_total,"matched_url_count":matched_url,"gold_text_count":text_total,"matched_text_count":matched_text,"missing_mapping_count":sum(not (x["matched_url_count"] or x["matched_text_count"]) for x in coverage_rows),"duplicate_evidence_count":0,"mapping_method":"canonical URL and normalized evidence text; labels and justifications excluded","rows":coverage_rows}
        COVERAGE.write_text(json.dumps(coverage,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

        all_results=[]; failures=[]; started=time.perf_counter()
        for row in rows:
            features=_features(row); urls,texts=_gold(row); query_pairs=_queries(row,features)
            for query_type,query in query_pairs:
                hits=_retrieve(con,query,10); hit_rank=None
                for rank,item in enumerate(hits,1):
                    if canonical_url(item.get("url")) in urls or any(t and norm_text(item["text"]).find(t[:500])>=0 for t in texts): hit_rank=rank; break
                item={"record_id":row.get("record_id"),"claim":str(row.get("claim", ""))[:500],"label":row.get("label"),"claim_type":(row.get("claim_types") or ["unknown"])[0],"query_type":query_type,"query":query,"gold_url_count":len(urls),"retrieved_chunk_ids":[h["chunk_id"] for h in hits],"retrieval_scores":[round(h["retrieval_score"],8) for h in hits],"hit_rank":hit_rank,"has_mapped_gold":bool(urls or texts)}
                all_results.append(item)
                if hit_rank is None: failures.append({**item,"failure_category":"retrieval_rank_failure" if hits else "missing_evidence"})
        runtime=round(time.perf_counter()-started,3)
    finally: con.close()
    grouped={}
    for q in sorted({x["query_type"] for x in all_results}): grouped[q]={"query_count":sum(x["query_type"]==q for x in all_results),**_metrics([x for x in all_results if x["query_type"]==q])}
    summary={"benchmark":"averitec","corpus_mode":"official_development_knowledge_store","result_label":LABEL,"claim_count":len(rows),"index":build,"evaluation_runtime_seconds":runtime,"overall":_metrics(all_results),"by_query_type":grouped,"coverage_adjusted":_metrics([x for x in all_results if x["has_mapped_gold"]]),"claims_without_mapped_gold":sum(not x["has_mapped_gold"] for x in coverage_rows),"failure_categories":dict(Counter(x["failure_category"] for x in failures)),"previous_internal_run":{"coverage":0.0,"recall_at_1":0.0,"recall_at_3":0.0,"recall_at_5":0.0,"recall_at_10":0.0,"mrr":0.0,"evidence_hit_rate":0.0,"interpretation":"zero scores were caused by zero gold-evidence coverage in the internal corpus"}}
    RESULTS.write_text(json.dumps({"summary":summary,"results":all_results},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    FAILURES.write_text(json.dumps({"result_label":LABEL,"failures":failures},indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    with CSV_RESULTS.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=["record_id","query_type","query","label","claim_type","hit_rank","has_mapped_gold"]); writer.writeheader(); writer.writerows({k:x.get(k) for k in writer.fieldnames} for x in all_results)
    comparison={"result_label":LABEL,"previous_internal_zero_coverage_run":summary["previous_internal_run"],"official_development_store_run":{"corpus_size":build["chunk_count"],"evidence_coverage":coverage["url_match_rate"],**summary["overall"],"runtime_seconds":runtime},"explanation":"The previous run had no gold evidence in its retrieval corpus. These results use the official development knowledge store and are meaningful only for mapped evidence; they are not live-web performance."}
    COMPARISON.write_text(json.dumps(comparison,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--claims", type=Path, default=CLAIMS)
    args = parser.parse_args()
    print(json.dumps(run(corpus=args.corpus, index=args.index, claims=args.claims), indent=2, ensure_ascii=False))
