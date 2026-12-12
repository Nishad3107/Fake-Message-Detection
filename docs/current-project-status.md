# Current Project Status

Audit date: 2026-12-12 (Asia/Kolkata)

## Executive status

**BLOCKED BY SPECIFIC MANUAL INPUT** for the full India-first multimodal and
evidence-grounded target. The repository is healthy enough to begin cleanup and
artifact verification, but it is not yet a complete multimodal fact-checking
system. Live retrieval remains disabled by configuration and policy.

This audit was non-destructive. It did not train, retrieve, rebuild, delete,
reset, commit, push, modify the frozen PHEME model, or modify external storage.
Rex was unavailable because its local control socket returned `operation not
permitted`; direct read-only shell inspection was used instead.

## Audit evidence

- Git branch: `main`, aligned with `origin/main` at `0f078003a8abe889290aee712bbdf57ecd467698`.
- Working tree: existing untracked AVeriTeC/model/split/test/report files are present; they were not modified.
- Backend tests: `134 passed, 2 warnings` in 17.94 seconds.
- Frontend tests: `1` test file, `6 passed`.
- Repository policy checks: passed.
- Environment check: passed; Python 3.11.14, dependencies, PHEME raw/processed data, and final artifact detected.
- `git diff --check`: passed at audit time.
- Latest recorded reproducibility run: passed, 2,271 PHEME records, about 62 seconds; frozen hashes were recorded as unchanged.

## Completed work

| Feature | File or directory | What it does | Verification status | Dependency | Research readiness |
|---|---|---|---|---|---|
| Repository structure and Git workflow | `README.md`, `docs/`, `Makefile`, `.github/workflows/ci.yml` | Documents setup, experiments, quality gates, Docker, and CI | Read; CI and repository checks inspected | Git history and local dependencies | Good foundation; needs cleanup of stale/legacy docs |
| PHEME raw dataset | `backend/data/raw/pheme/` | Local PHEME event tree | Present; 118,333 files; ignored by Git | Manual licensed download | Ready as a local research input, subject to license citation |
| PHEME validation and preparation | `backend/app/ml/validate_pheme.py`, `prepare_dataset.py` | Validates annotations and creates veracity records | Reports and generated processed file present | PHEME raw tree | Research-usable with documented limitations |
| PHEME EDA | `backend/app/ml/analyze_dataset.py`, `backend/data/reports/eda*` | Label, text, duplicate, and length analysis plus charts | Reports/charts present | Processed PHEME | Research-usable as descriptive EDA |
| Leakage-safe splitting | `create_splits.py`, `prepare_splits.py`, `backend/data/splits/`, `backend/data/processed/splits/` | Event/thread-disjoint train/validation/test partitions and preprocessing | Present; run metadata exists | Processed PHEME | Strong baseline; must preserve event-wise limitations |
| Classical text baselines | `train_baselines.py`, `tune_models.py`, `backend/models/baselines/`, `backend/models/tuned/` | Majority, Multinomial NB, Logistic Regression, and LinearSVC comparisons | Artifacts and reports present; tests pass | PHEME processed splits | Ready as reproducible baseline evidence |
| Frozen PHEME final model | `backend/models/final/final_pipeline.joblib` | Tuned TF-IDF + Multinomial NB classifier | Present; current SHA-256 `970e47d4...100117`, matching latest recorded metadata | PHEME split and final config | Frozen research control; not a factual verifier |
| Frozen PHEME evaluation | `backend/data/reports/model_comparison/` | Final metrics, predictions, confusion matrix, calibration, event results, and error analysis | Present; final test macro F1 0.211379 and ECE 0.378936 are explicitly caveated | Frozen final artifact and held-out events | Reportable only with caveats; not a success claim |
| Reproducible experiment runner | `backend/app/ml/run_experiment.py`, `backend/data/experiments/` | Runs validation through final evaluation into timestamped artifacts | Three recorded passed runs inspected; no audit rerun | Local PHEME data and dependencies | Good reproducibility prototype; runs are long relative to audit scope |
| Indian dataset audit | `backend/app/ml/prepare_indian_dataset.py`, `audit_indian_content.py`, `docs/indian-dataset-card.md` | Audits HinFakeNews schema, content variants, duplicates, and leakage | Audit reports present; workbook present locally | `backend/data/raw/indian/hinfakenews/HinFakeNews-V1.xlsx` | Not ready for model training until license, field mapping, and justification separation are approved |
| AVeriTeC/FEVER adapters | `backend/app/prepare_verification_benchmarks.py`, `averitec_utils.py`, `verification_dataset_metadata.py` | Keeps verification benchmarks separate from PHEME | AVeriTeC and FEVER raw/processed directories contain local files; tests pass | Licensed local releases | Adapter-ready; official claims require independent evaluation |
| AVeriTeC model prototypes | `backend/app/verification_models/`, `backend/models/verification/` | Verdict and entailment model training/pipeline code plus joblib artifacts | Tests pass; untracked files indicate work is not yet committed | Local AVeriTeC splits and SandDisk model/corpus paths | Development-only until provenance and independent evaluation are reconciled |
| Internal BM25 retrieval benchmark | `backend/app/run_averitec_internal_retrieval.py`, `backend/data/reports/verification/` | Offline retrieval benchmark and diagnostic reports | Reports present; benchmark is explicitly not official AVeriTeC performance | Local evidence corpus/index | Useful development evidence, not final paper evidence |
| Claim extraction contract | `backend/app/claim_extraction.py`, `docs/claim-extraction.md` | Rule-based extraction of dates, numbers, URLs, and claim-like spans | Fixtures and tests pass | Text input only | Baseline only; not robust multilingual extraction |
| Evidence schema and policy | `verification_contract.py`, `evidence_validation.py`, `config/verification_sources.yaml`, relevant docs | Defines citations, source metadata, temporal policy, abstention concepts, and source approval | Contracts/tests pass; all source candidates are pending review | Manual policy and source review | Specification-ready, not production verification |
| FastAPI backend | `backend/app/main.py`, `backend/app/api/routes.py`, `backend/app/services/` | Health, model info, prediction, batch prediction, history, and metrics routes | Backend tests pass | Frozen PHEME model and local SQLite | Working text prototype |
| History database | `backend/app/db/database.py`, `.env.example`, Docker volume | Persists successful predictions locally | Covered by tests | SQLite path and local runtime | Suitable for prototype; no auth/encryption/retention |
| React frontend | `frontend/src/` | Landing, analyzer, dashboard/history, methodology, and results pages | Frontend tests and build contract inspected; tests pass | `research-results.json`, API contract | Polished text research shell, not yet multimodal |
| Docker and CI | `docker-compose.yml`, `backend/Dockerfile`, `frontend/Dockerfile`, `.github/workflows/ci.yml` | Containerized backend/frontend and automated quality gates | Config inspected; repository/CI commands documented | Docker daemon for runtime verification | Good integration foundation; end-to-end runtime still needs a separate run |

## Current research results and interpretation

The frozen PHEME test set contains 297 records from two held-out events. The
frozen model reports accuracy 0.225589, macro F1 0.211379, weighted F1 0.232157,
log loss 1.694920, multiclass Brier score 0.314570, and ECE 0.378936. False
recall is 0.108108. These values demonstrate event-shift and calibration risk;
they do not support claims of reliable truth detection. The frontend correctly
labels results as probabilistic and research-only, but the claim should remain
prominent in every future modality.

## Incomplete work

| Feature | Current status | Missing files/input | Manual action | Risk | Recommended next step |
|---|---|---|---|---|---|
| HinFakeNews training | Audited, not trained | Approved text-field mapping and license decision | Approve license, `CONTENT` mapping, and exclusion of fake-article justifications | Leakage and redistribution risk | Finish cleanup, then create an explicitly separate Indian baseline experiment |
| AVeriTeC dev knowledge-store retrieval | Corpus/archive present on `/Volumes/SandDisk`; index missing | `/Volumes/SandDisk/averitec/averitec_dev_bm25.sqlite` is missing | Reconnect/verify SandDisk and approve offline corpus build | Storage loss or inconsistent index provenance | Build only after storage/source hash and protocol review |
| AVeriTeC external model path | Code expects `/Volumes/SandDisk/averitec/models`; directory missing | External model directory | Provide/approve model artifacts or retrain later with explicit approval | Pipeline cannot be reproduced from current paths | Resolve storage provenance before any retrieval/model run |
| FEVER official evaluation | Adapter files exist but no end-to-end research result is established | Licensed full release and evaluation manifest | Confirm license and desired split | Dataset mismatch/unsupported claim | Run adapter validation only after cleanup |
| Evidence pipeline | Contracts and offline components exist; live path disabled | Approved source registry, independent corpus, verified reranking/entailment evaluation | Review sources and enable only by explicit approval | Citation hallucination, temporal leakage, unsafe confidence | Complete component evaluation and abstention gates |
| Multimodal analysis | No image/video/OCR/social URL branch in current API/UI | Upload schemas, media processing, OCR/transcription stack, privacy policy | Decide deployment/privacy scope and hardware | High scope and compute risk | Establish modality-specific baselines before fusion |
| Frontend award-quality target | Current app is text-only and light-theme oriented | Input components, states, charts, accessibility/theme system | Review design direction and screenshots | UI may overstate unsupported capabilities | Implement from `frontend-award-quality-plan.md` after contracts stabilize |
| API/frontend integration | Text prediction and history are implemented; evidence/media contracts are not | Versioned multimodal/evidence response schemas | Approve contract boundaries | Frontend/backend drift | Add only contract-backed endpoints |
| Paper assets | Several reports and outline exist | Dataset/license tables, ablations, screenshots, architecture diagram, final citations | Review claims and sources | Overclaiming from one split | Produce assets after cleanup and verified experiments |

## Broken or risky work

- The `PredictionService` module docstring still says “automatic first-run model
  training” and imports training code, while the current documented backend
  contract says the frozen artifact is loaded and the application does not train
  at startup. This needs a code/doc alignment check before deployment.
- `.env` exists locally and is ignored; it was not exposed. `.env.example` is
  the reproducible source, but environment overrides and relative path behavior
  should be checked in a clean clone.
- The Makefile mixes safe inspection commands with commands that train, create
  corpora, or write large generated outputs. They are documented, but should be
  split or labeled more visibly before onboarding new contributors.
- `backend/data/experiments/` contains large ignored reproducibility outputs and
  many generated artifacts. They are valuable locally but must not be committed.
- `.DS_Store` is ignored, but an existing `backend/data/.DS_Store` was observed;
  cleanup should be a deliberate local action, not part of this audit.
- The current application has no image, OCR, video, or social URL implementation.
  Claim extraction explicitly returns `not_implemented` for those inputs.
- Source registry candidates are all pending review; `allowed_domains` is empty,
  and live retrieval is disabled. No citation claim should be presented as live.
- AVeriTeC internal retrieval reports are development-only and are not official
  AVeriTeC scores. The local train evidence corpus has known overlap concerns.
- HinFakeNews and AVeriTeC licenses/provenance require human review before
  redistribution or paper claims.
- The frozen PHEME test metrics are weak and poorly calibrated. Confidence must
  be displayed as model score/uncertainty, never as truth probability.
- Existing untracked AVeriTeC code, models, splits, tests, and docs are user work
  and must be reviewed before staging. They were not included in this audit's
  documentation-only change.

## Frozen artifacts and hash record

The following artifacts are protected for the next phase. Current SHA-256 values
match the latest recorded reproducibility metadata in
`backend/data/experiments/run_20261115T042341Z/experiment_summary.json`:

| Artifact | Current SHA-256 | Metadata match |
|---|---|---|
| `backend/models/final/final_pipeline.joblib` | `970e47d4feb636550f15cb2eb5a2375d81e9f2fc3e27aeced670b22a2f100117` | Yes; recorded unchanged before/after |
| `backend/data/reports/model_comparison/final_test_results.json` | `530444bfe058bf07a4cfdc7fb53f32bd366ce6daab6aceeacb3a0e9a7e5e4209` | Yes; recorded unchanged before/after |
| `backend/data/reports/model_comparison/final_confusion_matrix.json` | `dab0281dadb9c16673f4e56a6fdde1d781cd7f69231fbb66a3a88dec30a0de9c` | Yes; recorded unchanged before/after |
| `frontend/src/data/research-results.json` | `740ef8ed2d000fa6093c05e60b3c7a8eec5cf00712f58d4535960cdc0f1dc5ba` | Yes; recorded unchanged before/after |

`final_model_config.json` was also hashed locally (`448d37dfa314fc22ef3473d01171cd0fde0eb721b39ce7ed8a3617a465e38205`), but the latest summary's protected hash table did not include it. Add it to a future immutable manifest before changing the research UI.

Existing Git history is protected. No reset, deletion, commit, or push was performed.

## Lightweight verification record

| Check | Result |
|---|---|
| `git status`, branches, diff stat | Completed; branch `main`; pre-existing untracked work present |
| `git diff --check` | Passed |
| `make test` | Passed: 134 tests |
| `cd frontend && npm test -- --run` | Passed: 6 tests |
| `make repo-checks` | Passed |
| `make check-environment` | Passed |
| Makefile/config/CI/Docker inspection | Completed; no long-running task started |
| Rex pane inspection | Blocked by sandbox socket permission; no pane/session changes made |

## Current Project Status

**BLOCKED BY SPECIFIC MANUAL INPUT**: the next phase can begin with cleanup and
frozen-artifact verification, but AVeriTeC corpus/index provenance, Indian
dataset licensing/mapping, and the scope of commercial/privacy deployment need
human decisions before the full target can be completed.

## Top 10 Next Actions

1. Run project cleanup and normalize path/config documentation (high risk reduction; low-medium time).
2. Create an immutable frozen-artifact manifest including the final config and report hashes (high research importance; low time).
3. Review the existing untracked AVeriTeC work and decide what belongs in the next commit (high risk reduction; medium time).
4. Reconnect/verify SandDisk and decide whether the missing AVeriTeC BM25 index may be built (high research importance; manual dependency).
5. Approve HinFakeNews license, `CONTENT` mapping, and justification exclusion before training (high research importance; medium time).
6. Produce a verified text-model/evidence evaluation table with baselines, calibration, event generalization, and abstention criteria (high paper value; medium time).
7. Freeze versioned backend contracts for multimodal inputs, evidence, citations, and unsupported states (high product value; medium time).
8. Build the award-quality frontend shell and research visualizations using only verified data (high product value; medium-high time).
9. Add image/OCR, URL, and video branches as separate baselines with explicit privacy and runtime limits (high scope; high time).
10. Assemble paper/presentation/viva assets and perform an end-to-end audit without changing frozen controls (high completion value; medium time).

## Recommended Execution Order

1. Project cleanup.
2. Protect and verify frozen artifacts.
3. Finish pending AVeriTeC retrieval only if storage/source is available.
4. Train and compare text verdict models.
5. Create model and evidence evaluation tables.
6. Build award-quality frontend.
7. Add image/OCR/URL/video branches.
8. Integrate backend only where contracts require it.
9. Create research-paper assets.
10. Final end-to-end audit.

## Manual Work Required

- Reconnect/verify SandDisk before any AVeriTeC index build; do not modify it during reconnection.
- Approve dataset licenses and redistribution language for PHEME, HinFakeNews, AVeriTeC, and FEVER.
- Provide GPU access only if later model candidates require it; no GPU is needed for the current classical baselines.
- Approve external retrieval and the independent evidence corpus before enabling it.
- Review and approve source domains in `config/verification_sources.yaml`.
- Review research-paper claims, especially low test performance and calibration limitations.
- Review frontend screenshots for accessibility, uncertainty framing, and visual quality.
- Confirm whether commercial deployment is required; this changes authentication, retention, licensing, monitoring, and privacy requirements.

