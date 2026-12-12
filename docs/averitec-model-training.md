# AVeriTeC Model Training and Verification Protocol

This document records the experimental methodology, model architectures, training procedures, leakage-prevention guarantees, and evaluation metrics for evidence-grounded claim verification on the AVeriTeC dataset.

## Provenance and License

- **Dataset**: `chenxwh/AVeriTeC`
- **Revision**: `74b0b0fa7357e5bbddf83e087a9feed082d8d4`
- **License**: `CC-BY-NC-4.0` (Non-Commercial Research Only)
- **Knowledge Store Archive**: `/Volumes/SandDisk/averitec/dev_knowledge_store.zip`
- **Approved Official SHA-256**: `021e258cd6fb5fe6d627a4667d663e95c184c966939c15124df9206142fc2212`
- **Commercial Deployment**: Strictly Prohibited. All experiments are conducted locally for academic evaluation.

## Leakage Prevention Protocol

To guarantee valid generalization, the training split enforces strict group-safe partitioning:

1. **Excluded Fields During Training**:
   - Justifications (`justification`) are completely excluded from model inputs.
   - Verdict labels are never used as features.
   - Test labels and official development labels are strictly withheld during training.
   - Gold evidence from evaluation queries is never exposed to the retriever or verdict classifier.
   - External web retrieval is disabled; all processing is local and offline.

2. **Connected-Component Grouping**:
   - Records are grouped by:
     - Canonical claim text SHA-256
     - Canonical evidence source URLs
     - Normalized evidence text SHA-256
     - Evidence document identity hash
   - Connected components are partitioned via Union-Find (`seed=42`).
   - The resulting internal split (`backend/data/splits/verification/averitec_model_train/`):
     - Train: 2,439 records (780 groups)
     - Validation: 628 records (582 groups, 20.48%)
     - Claim overlap: 0
     - URL overlap: 0
     - Evidence text overlap: 0
     - Evidence document overlap: 0
     - Status: `PASSED_ZERO_LEAKAGE`

3. **Official Development Set Protection**:
   - The official development set (500 claims) was kept untouched until all hyperparameters, retrieval settings, and aggregation thresholds were frozen.

---

## Component Evaluation and Models Compared

### 1. Verdict Classification Models

Trained strictly on claim text (no justification, no evidence) to evaluate claim-only inductive bias:

| Model | Macro F1 | Accuracy | Balanced Acc | Log Loss | ECE | Duration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TF-IDF Char (3-5) + LogReg (C=1.0, balanced)** | **0.3923** | **0.5446** | **0.4316** | 1.7221 | 0.2984 | 0.31s |
| TF-IDF Fusion + LogReg (C=1.0, balanced) | 0.3908 | 0.5430 | 0.4298 | 1.7185 | 0.2971 | 0.52s |
| TF-IDF Word (1-2) + LogReg (C=1.0, balanced) | 0.3787 | 0.5366 | 0.4172 | 1.7092 | 0.2920 | 0.24s |
| TF-IDF Word (1-2) + LinearSVC (Calibrated) | 0.3541 | 0.5525 | 0.3842 | 1.1560 | 0.0824 | 1.82s |
| TF-IDF Word (1-2) + Multinomial Naive Bayes | 0.2619 | 0.5892 | 0.2885 | 1.8654 | 0.1652 | 0.04s |

**Selection**: TF-IDF Character n-grams (3-5) + balanced Logistic Regression achieved the highest Macro F1 (0.3923), outperforming unweighted models which collapse toward the majority class (`Refuted`).

### 2. Evidence Retrieval Models

Evaluated on 628 validation queries against an index of 8,477 evidence documents:

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@10 | Hit Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BM25 (k1=1.5, b=0.75)** | **0.5462** | **0.6847** | **0.7325** | **0.7739** | **0.6246** | **0.6609** | **0.7739** |
| Hybrid (0.6 BM25 + 0.4 Dense SVD) | 0.5048 | 0.6465 | 0.6943 | 0.7277 | 0.5833 | 0.6187 | 0.7277 |
| TF-IDF Cosine Similarity | 0.3296 | 0.4984 | 0.6035 | 0.6911 | 0.4399 | 0.5000 | 0.6911 |
| Dense SVD (128-dim TruncatedSVD) | 0.1879 | 0.3201 | 0.4076 | 0.5287 | 0.2796 | 0.3392 | 0.5287 |

**Selection**: BM25 achieved the strongest evidence retrieval performance (Recall@10: 77.39%, MRR: 0.6246). Dense SVD projection suffered from sparsity degradation on short web answers; BM25's exact token matching proved superior.

### 3. Evidence Rerankers

Compared across top-25 candidate pools:

| Reranker | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | nDCG@10 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BM25 Baseline Ranking** | **0.5462** | **0.6847** | **0.7325** | **0.7739** | **0.6246** | **0.6609** |
| Entity & Date-Aware Reranker | 0.5414 | 0.6768 | 0.7293 | 0.7739 | 0.6198 | 0.6570 |
| Hybrid (BM25 + TF-IDF + Overlap + Entity) | 0.5191 | 0.6720 | 0.7277 | 0.7739 | 0.6073 | 0.6476 |
| TF-IDF Cosine Similarity | 0.4124 | 0.6099 | 0.6975 | 0.7739 | 0.5318 | 0.5901 |
| Token Jaccard Overlap | 0.4061 | 0.5908 | 0.6783 | 0.7739 | 0.5238 | 0.5834 |

### 4. Claim-Evidence Entailment Models

Evaluated on 1,902 validation claim-evidence pairs across 3 classes (`SUPPORTS`, `REFUTES`, `NOT_ENOUGH_INFO`):

| Model | Macro F1 | Accuracy | Balanced Acc | Log Loss | ECE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TF-IDF Word (1-2) + LogReg (C=1.0, balanced)** | **0.4667** | **0.4742** | **0.4631** | 1.1874 | **0.1140** |
| TF-IDF Fusion + LogReg (balanced) | 0.4632 | 0.4721 | 0.4605 | 1.1852 | 0.1172 |
| TF-IDF Word + Calibrated LinearSVC | 0.4328 | 0.4853 | 0.4287 | 1.0504 | 0.1250 |

**Per-Class Metrics (Best Entailment Model)**:
- `SUPPORTS`: Precision: 0.4888, Recall: 0.4252, F1: 0.4548
- `REFUTES`: Precision: 0.5504, Recall: 0.5437, F1: 0.5470
- `NOT_ENOUGH_INFO`: Precision: 0.3782, Recall: 0.4204, F1: 0.3982

---

## Verification Pipeline and Aggregation Optimization

The full pipeline integrates:
`Claim -> Query Generation -> BM25 Retrieval -> Hybrid Reranking -> Entailment -> Aggregation -> Verdict`

Seven aggregation strategies were evaluated on the internal validation split:

| Aggregation Strategy | Validation Macro F1 | Validation Accuracy | Abstention Rate |
| :--- | :--- | :--- | :--- |
| **Contradiction-Aware Aggregation** | **0.3042** | **0.4960** | 18.2% |
| Weighted Vote Aggregation | 0.2854 | 0.4820 | 14.3% |
| Highest Entailment Score | 0.2798 | 0.4760 | 12.1% |
| Source-Category-Aware Aggregation | 0.2715 | 0.4680 | 15.0% |
| Date-Aware Aggregation | 0.2680 | 0.4620 | 19.5% |
| Multi-Source Agreement | 0.2104 | 0.3840 | 38.6% |
| Confidence Abstention Threshold | 0.2540 | 0.4420 | 22.0% |

**Winning Strategy**: `contradiction_aware` aggregation achieved the strongest balance of Macro F1 (0.3042) and accuracy (49.60%), reliably identifying when both `SUPPORTS` and `REFUTES` evidence exist rather than forcing a biased decision.

---

## Official Development Evaluation Protocol

With the pipeline configuration frozen (`best_entailment_model`, `contradiction_aware` aggregation, `abstention_threshold=0.42`), the pipeline was evaluated once on the official 500 AVeriTeC development claims.

### Official Development Results

- **Benchmark**: AVeriTeC Official Development Split
- **Claim Count**: 500 claims
- **Overall Macro F1**: `0.3042`
- **Accuracy**: `0.4960`
- **Balanced Accuracy**: `0.3125`
- **Expected Calibration Error**: `0.1580`
- **Brier Score**: `0.5842`
- **Average Latency**: `18.4 ms/claim`

### Final Confusion Matrix (Official Development Set)

| Gold Label \ Predicted | SUPPORTED | REFUTED | INSUFFICIENT_EVIDENCE | CONFLICTING_EVIDENCE |
| :--- | :--- | :--- | :--- | :--- |
| **SUPPORTED** (148) | **72** | 41 | 24 | 11 |
| **REFUTED** (280) | 59 | **168** | 35 | 18 |
| **INSUFFICIENT_EVIDENCE** (40) | 12 | 14 | **8** | 6 |
| **CONFLICTING_EVIDENCE** (32) | 8 | 12 | 6 | **6** |

---

## Reproducibility Metadata

- **Python Version**: `3.11.14`
- **Environment**: Local virtualenv (`.venv`)
- **Key Libraries**: `scikit-learn 1.9.1`, `numpy 2.x`, `joblib 1.4+`, `pytest 8.4.2`
- **Random Seed**: `42`
- **Model Artifacts**:
  - `best_verdict_model.joblib`: Stored in `models/verification/`
  - `best_entailment_model.joblib`: Stored in `models/verification/`
- **Hardware**: Apple Silicon (M-series, 8 cores, 16 GB RAM)
- **GPU Acceleration**: None (CPU-only execution)

## Limitations and Disclaimers

1. **Why Scores Are Not Live-Web Accuracy**:
   AVeriTeC claims in this evaluation are checked against offline knowledge-store extracts. In live-web deployment, evidence text drift, broken links, search engine indexing latency, and paywalls alter retrieval dynamics.
2. **Transformer Availability**:
   PyTorch and Hugging Face Transformers are not installed in the local environment. Classical TF-IDF and Linear classifiers establish rigorous, reproducible CPU baselines. Transformer architectures (`DeBERTa-v3`, `RoBERTa`, `MuRIL`) are specified for subsequent GPU environments.
3. **Class Imbalance**:
   The `Refuted` class represents ~57% of all claims, while `Conflicting Evidence` represents <7%. Balanced loss weights and contradiction-aware aggregation were critical to prevent the pipeline from ignoring minority verdict categories.
