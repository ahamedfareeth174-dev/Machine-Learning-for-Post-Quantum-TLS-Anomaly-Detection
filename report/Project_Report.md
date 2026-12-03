# Explainable Machine Learning for Post-Quantum TLS Anomaly Detection

**Course:** CSC 502 — Machine Learning  
**Dataset:** CIC-PQC_OAV v1 (Canadian Institute for Cybersecurity)

---

## Student name(s)

- Ahamed Fareeth  
- Talha Khan  

*(Edit names above if your submission roster differs.)*

---

## Introduction

Transport Layer Security (TLS) is migrating toward post-quantum cryptography (PQC). Hybrid TLS 1.3 handshakes that negotiate lattice-based key encapsulation (for example ML-KEM / Kyber) alongside classical ECDH produce larger payloads and longer handshake times than classical TLS. That behavioral shift creates two operational risks:

1. **False alarms** — legacy intrusion-detection rules may flag legitimate PQC handshakes as suspicious because they look “too large” or “too slow.”
2. **Missed attacks** — real downgrade, algorithm-mismatch, network-abuse, and mimicry attacks can hide inside the same large hybrid handshake footprint.

This project builds a **supervised anomaly detector** for hybrid Post-Quantum TLS sessions. Using only **encrypted-handshake metadata** (sizes, entropy, timing, negotiated algorithms, connection outcome)—without decrypting application data—we classify each session as **Normal** or **Anomaly**. We compare three classical models (Logistic Regression, Random Forest, and XGBoost), tune decision thresholds on validation F1, evaluate on a held-out test set, and explain predictions with **SHAP**. An interactive demo (**PQC-TLS Sentinel**) lets an analyst load a test session, inspect anomaly probability versus a validation-tuned threshold, and view top feature contributions.

**Project goals**

- Detect PQC-TLS anomalies from tabular encrypted metadata.
- Handle class imbalance (~12.5% anomalies) with class weighting and threshold tuning.
- Prefer high precision (few false positives) while measuring residual false negatives.
- Provide global and local explainability suitable for security analysts.

---

## Data source(s)

**Primary source:** [CIC-PQC_OAV v1](https://www.unb.ca/cic/datasets/pqc-oav-dataset-2025.html) — *Post-Quantum Cryptography Operational Assurance / Verification* dataset from the University of New Brunswick Canadian Institute for Cybersecurity.

**Citation (dataset / related work):**  
Michael O. Mills and Ali A. Ghorbani, “Beyond Rules: Behavioral Anomaly Detection for Post-Quantum Cryptography Operational Assurance in TLS,” *Journal of Information Security and Applications* (under review), 2025.

**Local project files**

| File | Role |
|------|------|
| `Dataset/ml_features_and_labels.csv` | One row per session: 32 ML features, binary `label`, official `split`, `taxonomy`, `ID` |
| `Dataset/scenario_manifest.csv` | Scenario metadata (`taxonomy_class`, `subtype`, `operational_class`, …) |
| `Dataset/raw_sessions.jsonl` | Session-level raw records (supporting material) |

**Scale and labels**

| Quantity | Value |
|----------|------:|
| Total sessions | 40,010 |
| Normal (`label = 0`) | 35,000 (~87.5%) |
| Anomaly (`label = 1`) | 5,010 (~12.5%) |
| ML features | 32 |
| Official split | train 24,006 / val 8,002 / test 8,002 |

Anomalies span multiple scenario subtypes (500 each for most attack/network types; 10 for `malformed_keyshare`), including algorithm and PKI threats (`kem_mismatch`, `hybrid_pki`, `raf_downgrade_overt`, `raf_alg_mismatch`, `data_exfil`, `gray_mimicry`), network stress (`high_latency`, `high_loss`, `high_jitter_classic`), protocol misuse (`pqc_over_tls12`), and malformed key shares. Normal traffic is labeled `baseline_normal`.

Feature families include handshake volume (`e2c_total_bytes`, client/server record lengths, key-share size), Shannon entropy of Hello headers and early ciphertext, timing characteristics and flow duration, certificate parse success, one-hot algorithm suite indicators (e.g. `mlkem768`, `mlkem1024`, `x25519`), TLS version / cipher context, and connection outcome (Success / Failure / Incomplete).

---

## Data processing

We treat the CIC feature table as the modeling input and keep the authors’ **official train / validation / test split** (no random re-split). Re-splitting could leak scenario structure across folds and would make results incomparable to the dataset design.

**Pipeline steps**

1. **Load & validate schema** — require unique session `ID`, binary labels `{0, 1}`, and split values `{train, val, test}` (`src/data.py`).
2. **Feature matrix** — drop metadata columns (`label`, `split`, `taxonomy`, `ID`); cast remaining columns to float.
3. **Missing values** — median imputation with missingness indicators (`SimpleImputer(strategy="median", add_indicator=True)`). Entropy and timing fields are the main incomplete columns.
4. **Scaling (Logistic Regression only)** — `StandardScaler` after imputation; tree models use raw imputed values.
5. **Class imbalance** — Logistic Regression and Random Forest use balanced class weights; XGBoost uses `scale_pos_weight = n_neg / n_pos` on the training set.
6. **Threshold selection** — for each model, compute validation anomaly probabilities, choose the cutoff that maximizes validation F1 via the precision–recall curve, then **freeze** that threshold for the test set (avoids optimistic threshold hacking on test).
7. **Manifest join (analysis / demo)** — join test predictions to `scenario_manifest.csv` for subtype recall and demo session cards.

Exploratory analysis (notebook `Dataset/PQC_TLS.ipynb` and report figures) shows class imbalance (Figure 1) and separation in handshake size, entropy, and duration between Normal and Anomaly (Figure 2), supporting a supervised tabular approach rather than a single hand-written rule.

---

## Model(s)

All models are `sklearn` pipelines trained only on the **train** split (`src/models.py`, `src/train_and_export.py`).

### 1. Logistic Regression (linear baseline)

- Median impute → standardize → `LogisticRegression(class_weight="balanced", max_iter=3000)`.
- Interpretable coefficients; strong baseline for roughly linearly separable structure.

### 2. Random Forest (best overall)

- Median impute → `RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample")`.
- Captures nonlinear interactions among size, timing, and crypto-context features.
- Selected as **best model by validation F1**.

### 3. XGBoost (boosted trees)

- Median impute → `XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=…, tree_method="hist")`.
- Competitive with Random Forest; nearly tied on test metrics.

**Explainability.** For tree models we apply SHAP (`TreeExplainer`) to produce:

- Global beeswarm / mean-|SHAP| rankings (which features drive anomaly scores overall).
- Local waterfall plots for individual sessions (correct anomaly, false negative, correct normal).

**Demo.** Trained pipelines, thresholds, metrics, and sample test sessions are exported to `artifacts/` and served by the FastAPI demo in `demo/`.

---

## Evaluation

**Protocol.** Fit on train → tune threshold on validation F1 → report metrics on the held-out **test** set (1,002 anomalies / 8,002 sessions). Primary metrics: Precision, Recall, F1, PR-AUC, ROC-AUC, false positives (FP), and false negatives (FN).

### Test-set results

| Model | Threshold | Precision | Recall | F1 | PR-AUC | ROC-AUC | FP | FN |
|-------|----------:|----------:|-------:|---:|-------:|--------:|---:|---:|
| Logistic Regression | 0.850 | 1.000 | 0.814 | 0.898 | 0.931 | 0.983 | 0 | 186 |
| **Random Forest** | **0.832** | **1.000** | **0.822** | **0.903** | **0.934** | **0.984** | **0** | **178** |
| XGBoost | 0.964 | 1.000 | 0.819 | 0.901 | 0.932 | 0.983 | 0 | 181 |

**Findings**

- All three models achieve **precision = 1.0** on the test set after validation-tuned thresholds (zero false positives). That is desirable for operations: the detector rarely “cries wolf.”
- **Random Forest** is best by validation and test F1 (≈ 0.903), with recall ≈ 82.2% and ROC-AUC ≈ 0.984.
- Residual error is almost entirely **false negatives** (178 missed anomalies for RF). Confusion matrices (Figure 3) make this pattern clear.
- **Subtype recall (RF):** most anomaly subtypes are detected well; the hardest misses concentrate in `hybrid_pki` (93 FN) and `high_loss` (84 FN), with a single `high_jitter_classic` miss. Those subtypes often resemble legitimate hybrid PQC traffic in size/timing space (Figure 4).
- **SHAP (Figures 5–7):** handshake bytes, entropy, duration, and algorithm-suite indicators dominate global importance. Local waterfalls show that false negatives often sit near the decision boundary, with features pushing both toward and away from “Anomaly.”

---

## Limitations

1. **False-negative subtypes.** High precision comes with incomplete recall on subtle anomalies (`hybrid_pki`, `high_loss`). A security operations deployment that needs near-perfect attack coverage would need cost-sensitive thresholds, ensembling, or subtype-specific detectors.
2. **Encrypted metadata only.** Features do not include decrypted payloads or full packet sequences. Attacks that leave size/timing/crypto-context nearly unchanged may be invisible.
3. **Dataset / lab distribution.** CIC-PQC_OAV scenarios are controlled. Real enterprise mixes of clients, middleboxes, and partial PQC rollouts may shift feature distributions (domain shift).
4. **Threshold policy.** Maximizing validation F1 yields a high cutoff and zero test FP in this run; other operating points (higher recall, lower precision) were not fully explored in a ROC/PR operating-curve deployment study.
5. **Model family.** We focused on classical tabular ML suitable for the course and for SHAP. Deep sequence models or unsupervised / semi-supervised detectors were out of scope.
6. **Label taxonomy dependence.** Performance is measured against the dataset’s binary Normal/Anomaly labels and published subtypes; different operational definitions of “anomaly” could change both training targets and success criteria.

---

## Conclusions

Behavioral machine learning on **encrypted hybrid PQC-TLS handshake metadata** can separate Normal from Anomaly sessions with strong ranking quality (ROC-AUC ≈ 0.98) and, under a validation-F1 threshold, **perfect test precision**. Among Logistic Regression, Random Forest, and XGBoost, **Random Forest** performed best (test F1 ≈ 0.903, recall ≈ 82.2%). SHAP explanations make model decisions auditable for analysts, and the PQC-TLS Sentinel demo shows how classification and feature attributions can sit in an operational workflow.

The main open challenge is **recall on hard subtypes** that look like normal PQC traffic. Future work includes cost-sensitive or stacked models for those subtypes, streaming / online scoring for live TLS monitors, and robustness evaluation under realistic PQC migration traffic.

---

## References

1. CIC-PQC_OAV Dataset (2025). University of New Brunswick, Canadian Institute for Cybersecurity. https://www.unb.ca/cic/datasets/pqc-oav-dataset-2025.html  
2. Michael O. Mills and Ali A. Ghorbani. “Beyond Rules: Behavioral Anomaly Detection for Post-Quantum Cryptography Operational Assurance in TLS.” *Journal of Information Security and Applications* (under review), 2025.  
3. Project repository artifacts: `Dataset/PQC_TLS.ipynb`, `src/`, `demo/`, `report/figures/`.

---

## Appendix — figure index

Figures generated under `report/figures/` (see also `FIGURE_CAPTIONS.md`):

1. `01_class_imbalance.png` — Normal vs Anomaly counts  
2. `02_numeric_boxplots.png` — Handshake size, entropy, duration by class  
3. `03_confusion_*.png` — Test confusion matrices (LR / RF / XGBoost)  
4. `04_subtype_recall.png` — Anomaly recall by subtype (Random Forest)  
5. `05_shap_summary.png` — Global SHAP beeswarm  
6. `06_shap_mean_abs.png` — Top features by mean |SHAP|  
7. `07_shap_waterfall_*.png` — Local explanations (correct anomaly / FN / correct normal)  
8. `08_demo_hero.png` / `09_demo_analyzer.png` / `10_demo_metrics.png` — Demo UI screenshots  
