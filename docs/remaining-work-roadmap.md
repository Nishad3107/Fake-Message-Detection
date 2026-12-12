# Remaining Work Roadmap

This roadmap separates the existing research prototype from the planned
India-first multimodal system. Every phase must preserve the frozen PHEME
control and avoid fabricated predictions or metrics.

## Phase 1: Project cleanup

- Inventory and resolve path differences between repository-relative paths,
  Docker paths, `.env`, and external `/Volumes/SandDisk` paths.
- Correct stale documentation, especially language that implies startup training
  or completed evidence verification.
- Decide how to handle local `.DS_Store` files; keep the ignore rule and remove
  files only as a separately approved cleanup action.
- Review all existing untracked AVeriTeC files before staging.
- Verify Git status, branches, clean-clone setup, and every Makefile target's
  prerequisites. Mark long-running targets clearly.
- Keep raw datasets, models, SQLite files, secrets, generated reports, and USB
  files out of commits.

## Phase 2: Award-quality research frontend

Build only against verified backend contracts and saved research artifacts.

- Landing page: India-first purpose, honest limitations, research status, and a
  clear “analyze” entry point.
- Interactive analyzer: text, image upload, OCR text, video upload/keyframe
  preview, and social-media URL input with unsupported/error states.
- Evidence timeline, source cards, citation panel, temporal context, and
  abstention state; never show fabricated evidence.
- Confidence and uncertainty display that distinguishes model score, calibration,
  and factual verification.
- Model comparison dashboard, dataset explorer, methodology page, error
  analysis page, interactive confusion matrix, and event/domain generalization
  charts sourced from verified JSON.
- Indian-language support for Hindi, Hinglish/Romanized Hindi, and English;
  include clearly labeled examples and language detection status.
- Dark/light theme, mobile responsive layout, reduced-motion mode, keyboard and
  screen-reader accessibility, and purposeful loading/empty/error states.
- Add visual regression/screenshot review before paper capture.

## Phase 3: ML model improvement

Do not combine modalities before individual baselines are evaluated.

| Task | Dataset | Input/label | Candidates | Split and primary metric | Risks/runtime/hardware | Status |
|---|---|---|---|---|---|---|
| PHEME rumor classification | PHEME | Source text; `true/false/unverified` | Frozen MNB, Logistic Regression, LinearSVC, calibrated linear model | Event/thread grouped; macro F1 | Event/topic leakage; CPU minutes | Frozen control exists |
| HinFakeNews article classification | HinFakeNews | `CONTENT` only after approval; fake/real | TF-IDF LR/NB/LinearSVC, character n-grams | Domain/grouped and deduplicated; macro F1 | Justification leakage and license risk; CPU minutes | Audited, training blocked |
| AVeriTeC claim-verdict classification | AVeriTeC | Claim and approved fields; verdict | TF-IDF LR/NB, structured baseline, later transformer | Claim/source/time-safe; macro F1 and per-class recall | Verdict/justification leakage; CPU to GPU | Prototype artifacts present, provenance review needed |
| Evidence retrieval | AVeriTeC/local corpus | Claim/query → passages | BM25, sparse/dense hybrid | Independent corpus; Recall@1/5/10, MRR | Train-corpus overlap; CPU/index storage | Internal BM25 exists, not official |
| Evidence reranking | AVeriTeC/local corpus | Claim + retrieved passage | Cross-encoder or lexical reranker | NDCG/MRR/Recall@k | Query leakage and model download; GPU preferred | Code/report scaffolding exists |
| Claim-evidence entailment | AVeriTeC/FEVER-compatible pairs | Claim + evidence → support/refute/unknown | TF-IDF baseline, NLI model | Grouped/source-safe; macro F1, per-class recall | Label mapping and temporal mismatch; GPU for transformers | Prototype artifacts/tests exist |
| URL analysis | Licensed URL fixtures and source registry | URL, metadata, fetched excerpt only when approved | Domain/source policy baseline, metadata model | Temporal/domain split; abstention precision | Privacy, robots/terms, live drift; network approval | Contract/policy only |
| Image analysis | India-first labeled image/post corpus | Image and optional text → label | Image embedding baseline, OCR + text baseline | Creator/event/group split; macro F1 | Copyright/privacy and label scarcity; GPU likely | Not implemented |
| OCR-based analysis | Labeled image-with-text subset | OCR text + OCR confidence → label | OCR engine + text baseline | Image/source-disjoint; macro F1, CER/WER | Script/language errors; CPU/GPU dependent | Not implemented |
| Video analysis | Labeled short-video subset | Keyframes, audio transcript, metadata → label | Frame baseline, ASR+text, late fusion | Creator/event split; macro F1 and recall | Large compute/storage; GPU strongly preferred | Not implemented |
| Multimodal fusion | Intersection of approved modalities | Modality-specific outputs → final label/abstain | Late fusion, gated fusion | Strict source/event split; macro F1, calibration, abstention | Missing modalities and shortcut learning; GPU likely | Plan only |

Success means strong macro F1, good per-class recall, low calibration error,
robust unseen-event performance, valid retrieval, correct citations, safe
abstention, and reproducible artifacts—not 100% accuracy.

## Phase 4: Evidence-grounded verification

| Pipeline stage | Current state | Completion criterion |
|---|---|---|
| Claim extraction | Working rule-based baseline and fixtures | Evaluated multilingual extractor with span-level errors |
| Search query generation | Contract/scaffolding; no live search | Reproducible query generator benchmarked on claims |
| Evidence retrieval | Offline BM25/internal benchmark works; official independent retrieval incomplete | Independent corpus and Recall@k/MRR results |
| Evidence reranking | Prototype/report scaffolding | Held-out reranker comparison |
| Claim-evidence entailment | Prototype artifacts and tests | Leakage-safe NLI evaluation |
| Evidence aggregation | Contract/pipeline logic exists | Contradiction-aware aggregation with threshold sweep |
| Citation generation | Schema/validation exists | Every supported verdict points to validated source/quote/time |
| Abstention | Policy concept and thresholds exist | Selective-risk/coverage evaluation and UI state |
| Temporal validation | Policy exists; live evidence disabled | Date-aware benchmark and temporal failure analysis |

Only the first-stage contract and offline development components should be
described as present today. The complete chain is not production-complete.

## Phase 5: Indian multimodal expansion

Run separate experiments for Hindi text, Hinglish/Romanized Hindi, English
Indian news, image-only posts, image-with-text posts, OCR, video keyframes,
video audio transcription, social URLs, and Indian source verification. For each,
freeze the dataset/version, license, split groups, label policy, metrics,
runtime, and error taxonomy. Evaluate each baseline before any fusion experiment.

## Phase 6: Research paper completion

Prepare dataset tables, licenses, preprocessing description, model comparison,
training-time and hyperparameter tables, confusion matrices, calibration
charts, error analysis, ablations, cross-dataset evaluation, generalization
analysis, limitations, ethics/privacy, reproducibility appendix, architecture
diagram, frontend screenshots, and demo workflow. Every number must link to a
saved report and frozen artifact hash.

