# Model Training Plan

This plan is execution-ready but intentionally not executed by the audit. It
keeps datasets and modalities separate, protects the frozen PHEME control, and
requires artifact/report hashes for every completed experiment.

| ID | Dataset | Model | Inputs / excluded fields | Split and leakage prevention | Hyperparameters | Metrics | Runtime / hardware | Artifact path | Paper section | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| PHEME-CTRL | PHEME | Frozen tuned MNB + TF-IDF | `text_original`; exclude event tokens only by documented preprocessing, no labels/IDs | Existing event/thread split; test untouched | word ngrams (1,2), min_df=3, alpha=.1, fit_prior=false | Macro F1, per-class recall, ECE, Brier | ~1 min CPU for evaluation | `backend/models/final/` | Baseline/control | Frozen |
| PHEME-BL | PHEME | Majority, MNB, LR, LinearSVC | Text only; exclude event/thread/source IDs from features | Train/validation comparison; vectorizer train-only | Existing recorded search/config | Validation macro F1, weighted F1 | Seconds CPU | `backend/models/baselines/` | Baselines | Complete |
| PHEME-TUNE | PHEME | Grouped tuned LR/MNB/SVC | Text only | StratifiedGroupKFold by event on train; validation for selection | Existing search space in tuning report | CV macro F1 mean/std; validation macro F1 | Seconds–minutes CPU | `backend/models/tuned/` | Model selection | Complete |
| PHEME-EVAL | PHEME | Frozen candidate refit train+validation | Text only; test never used for selection | Two unseen test events | Frozen config | Macro/weighted F1, per-class recall, log loss, Brier, ECE, event-wise metrics | ~10 sec CPU | `backend/data/reports/model_comparison/` | Final results | Complete; weak generalization |
| HIN-BASE | HinFakeNews | TF-IDF LR/MNB/LinearSVC | Approved `CONTENT`; exclude `BOOL` explanations, labels, URLs if leakage audit requires | Domain/near-duplicate grouped split | Document seed and class weighting | Macro F1, fake recall, real recall, calibration | Minutes CPU | `backend/models/indian/` | Indian baseline | Blocked on license/mapping |
| AV-VERDICT | AVeriTeC | Verdict classifiers | Claim plus approved metadata; exclude answer justification, verdict wording, evidence text | Claim/source/time-aware train/validation; official dev/test held back | Existing artifact config; record seed | Macro F1, per-class recall, confusion matrix | Minutes CPU; GPU optional | `backend/models/verification/` | Verification model | Prototype; provenance review |
| AV-RET | AVeriTeC | BM25 baseline | Claim/query and independent evidence chunks; exclude answer text from query | Independent corpus; no train-answer corpus for final score | Tokenizer, k1/b from config | Recall@1/3/5/10, MRR, hit rate | Index build may be minutes; CPU/storage | SandDisk corpus/index | Retrieval | Internal-only; index missing |
| AV-RERANK | AVeriTeC | Lexical/cross-encoder reranker | Claim + candidate passage; exclude gold relevance from input | Retrieval candidates from train; dev/test untouched | Record top-k and threshold | NDCG, MRR, Recall@k | Minutes CPU or GPU | `backend/models/verification/` | Evidence ranking | Planned |
| AV-NLI | AVeriTeC/FEVER | Entailment baseline | Claim + evidence; exclude verdict/justification leakage | Source/claim grouped | Record label mapping and class weights | Macro F1, per-class recall, calibration | CPU baseline; GPU for transformer | `backend/models/verification/` | Entailment | Prototype |
| URL-BASE | Approved URL fixtures | Source-policy/metadata model | URL/domain/title/time; no fetched page unless approved | Domain/time split | Policy thresholds | Abstention precision, coverage, source recall | CPU; network disabled | `backend/models/url/` | URL branch | Planned |
| IMG-BASE | Licensed India-first image set | Image embedding classifier | Pixels and optional OCR kept as separate runs | Creator/event/source grouped | Fixed image encoder and seed | Macro F1, per-class recall, calibration | GPU preferred | `backend/models/image/` | Image branch | Planned |
| OCR-BASE | Image-with-text subset | OCR + text classifier | OCR text/confidence; exclude gold text and labels | Image/source disjoint | OCR version and text config | Macro F1, OCR CER/WER, recall | CPU/GPU | `backend/models/ocr/` | OCR branch | Planned |
| VID-FRAME | Licensed short videos | Keyframe classifier | Sampled frames; no audio in this run | Creator/event grouped | Sampling FPS/count recorded | Macro F1, recall, runtime/video | GPU preferred; high storage | `backend/models/video/` | Video branch | Planned |
| VID-ASR | Licensed short videos | ASR + text classifier | Transcript and ASR confidence; no frames | Creator/event grouped | ASR model/version recorded | Macro F1, WER, recall | GPU preferred | `backend/models/video/` | Audio branch | Planned |
| FUSION-BASE | Approved intersection | Late-fusion/gated model | Only outputs from completed modality baselines | Strict source/event split; missing modality mask | Fusion weights learned on train only | Macro F1, ECE, coverage-risk | GPU likely | `backend/models/multimodal/` | Fusion/ablation | Blocked until baselines |

## Artifact requirements

Each run must save the dataset manifest/hash, split manifest, preprocessing
config, dependency versions, seed, hyperparameters, metrics JSON/CSV, confusion
matrix, calibration data, error samples with privacy controls, runtime, model
artifact, and a SHA-256 manifest. Test data may be read only after selection is
frozen.

## Stop conditions

Stop and review if a field contains labels, verdicts, answer justifications,
gold evidence, duplicate source content, or future timestamps. Stop if a model
cannot produce per-class recall, calibration diagnostics, or abstention behavior.
Do not use a validation score, internal train-corpus retrieval score, or model
confidence as evidence that a claim is true.

