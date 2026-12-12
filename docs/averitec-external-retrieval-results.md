# AVeriTeC External Development Retrieval Benchmark

Status: **BLOCKED BY STORAGE CAPACITY — no retrieval benchmark was run**

Audit date: 2026-12-13 (Asia/Kolkata)

## Executive result

The official AVeriTeC development knowledge-store archive was readable from
SandDisk and its SHA-256 matched the supplied official checksum. Extraction and
BM25 indexing were intentionally not attempted because SandDisk had only
approximately 23 GiB free while the archive expands to approximately 36.55 GiB
and the required safety threshold is 45 GiB.

No external files were deleted, copied, modified, or overwritten. No URLs were
opened, no pickle files were executed or deserialized, no model was trained,
and live retrieval remains disabled.

## Provenance and safety checks

| Check | Result |
|---|---|
| External mount | `/Volumes/SandDisk` present and readable |
| Archive | `/Volumes/SandDisk/averitec/dev_knowledge_store.zip` present |
| Archive size | 11,537,899,362 bytes |
| MIME/type | ZIP archive; stored/deflated members |
| SHA-256 | `021e258cd6fb5fe6d627a4667d663e95c184c966939c15124df9206142fc2212` — matches supplied official hash |
| Official repository | `chenxwh/AVeriTeC` |
| Official revision | `74b0b0fa7357e5bbddf83e087a9feed082d8d4` |
| License | CC-BY-NC-4.0 |
| ZIP members | 501 total: one directory and 500 JSON files |
| Uncompressed size | 36,550,657,230 bytes |
| Unsafe paths | None detected; no absolute or parent-traversal names |
| Symlinks | None detected in ZIP metadata |
| Free space | Approximately 23 GiB |
| Required free space | At least 45 GiB before extraction |

The requested `docs/verification-evidence-architecture.md` was not present in
the repository during this audit. The available evaluation policy and existing
retrieval documentation were used instead; this missing document should be
restored or its intended replacement confirmed before paper finalization.

## Extraction and index state

The following paths were checked:

- Archive: `/Volumes/SandDisk/averitec/dev_knowledge_store.zip` — present and hash-verified.
- Requested extraction path: `/Volumes/SandDisk/averitec/dev_knowledge_store_extracted/` — not present.
- Existing external source directory: `/Volumes/SandDisk/averitec/dev_knowledge_store/` — present from prior work; not overwritten or re-extracted in this task.
- Existing processed corpus directory: `/Volumes/SandDisk/averitec/processed_dev_corpus/` — present from prior work; not accepted as a newly verified extraction for this task.
- BM25 index: `/Volumes/SandDisk/averitec/averitec_dev_bm25.sqlite` — missing.

Because the current archive could not safely be extracted under the available
space, the existing external directories were not used to claim a current
benchmark. The repository-side builder and evaluator remain ready for a later
offline run after storage is expanded or the archive is processed on a drive
with the required headroom.

## Retrieval benchmark

No BM25 index was created, so all retrieval metrics are **not available**:

| Metric | Result |
|---|---:|
| Corpus document count | Not measured in this run |
| Evidence-document/chunk count | Not measured in this run |
| Duplicate documents removed | Not measured in this run |
| Index size | Not applicable; index not created |
| Extraction runtime | Not applicable; extraction not run |
| Indexing runtime | Not applicable; indexing not run |
| Recall@1 / @3 / @5 / @10 | Not available |
| MRR | Not available |
| Evidence hit rate | Not available |
| Missing-evidence count | Not available |

The prepared development claims are available at
`backend/data/processed/verification/averitec/dev.jsonl`. The existing
evaluator is configured to use claim text, extracted entities, location, claim
date, and fact-check questions. It excludes labels and justifications from
queries, preserves source URLs and evidence text for matching, uses SQLite FTS5
BM25 with OR-joined quoted tokens, and reports Recall@1/3/5/10, MRR, evidence
hit rate, coverage, query-type groups, and failure categories.

The evaluator's configured BM25 parameters are SQLite FTS5 defaults with
`bm25(chunks)` ranking; it uses `top_k=10`, no live URL access, and canonical URL
or normalized evidence-text matching. This configuration has not been executed
against the official corpus in this task.

## Research-validity interpretation

This result is **development-only and incomplete**, not an AVeriTeC leaderboard
result. No zero metrics are reported: a benchmark was not run, and any future
zero score must first be interpreted against measured gold-evidence coverage.

The future run must distinguish:

1. Evidence present in the searchable official development store.
2. Evidence absent from that store, which cannot support a retrieval-hit claim.
3. Internal development retrieval, which is separate from independent or
   leaderboard evaluation.
4. Retrieval success, which does not prove that a claim is factually true.

The AVeriTeC development store is licensed CC-BY-NC-4.0. Redistribution,
commercial deployment, and paper wording require license review and provenance
documentation. The archive and any generated corpus/index must remain external
to Git and must not be staged.

## Required next step

Reconnect or expand storage so that at least 45 GiB is free, then re-check the
archive hash and ZIP safety before extracting. Only then run the existing
external corpus builder and evaluator, keeping the corpus and SQLite index on
SandDisk. Record the actual counts, runtimes, index byte size, coverage, and
metrics in this document and the JSON summary.
