"""Build Project_Report.docx from report content + figures."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
OUT = ROOT / "Project_Report.docx"


def set_run_font(run, *, size=11, bold=False, italic=False, color=None):
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        set_run_font(run, size={1: 16, 2: 13, 3: 12}.get(level, 11), bold=True)
    return h


def add_para(doc, text, *, bold=False, italic=False, size=11, space_after=8):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(0)
    # Support simple **bold** segments
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        run = p.add_run(part)
        set_run_font(run, size=size, bold=bold or (i % 2 == 1), italic=italic)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        parts = item.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            run = p.add_run(part)
            set_run_font(run, size=11, bold=(i % 2 == 1))


def add_numbered(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(4)
        parts = item.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            run = p.add_run(part)
            set_run_font(run, size=11, bold=(i % 2 == 1))


def add_table(doc, headers, rows, col_widths=None):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for j, h in enumerate(headers):
        hdr[j].text = ""
        run = hdr[j].paragraphs[0].add_run(h)
        set_run_font(run, size=10, bold=True)
    for i, row in enumerate(rows):
        cells = table.rows[i + 1].cells
        for j, val in enumerate(row):
            cells[j].text = ""
            run = cells[j].paragraphs[0].add_run(str(val))
            set_run_font(run, size=10, bold=("Random Forest" in str(val) and j == 0))
    if col_widths:
        for row in table.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Inches(w)
    doc.add_paragraph()
    return table


def add_figure(doc, filename, caption, width=5.8):
    path = FIGURES / filename
    if not path.exists():
        add_para(doc, f"[Missing figure: {filename}]", italic=True)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(12)
    r = cap.add_run(caption)
    set_run_font(r, size=10, italic=True, color=RGBColor(0x44, 0x44, 0x44))


def main():
    doc = Document()

    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    # Title
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run(
        "Explainable Machine Learning for\nPost-Quantum TLS Anomaly Detection"
    )
    set_run_font(r, size=20, bold=True)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = meta.add_run("CSC 502 — Machine Learning\n")
    set_run_font(r, size=12)
    r = meta.add_run("Dataset: CIC-PQC_OAV v1 (Canadian Institute for Cybersecurity)")
    set_run_font(r, size=11, italic=True)

    # Student names
    add_heading(doc, "Student name(s)", 1)
    add_bullets(doc, ["Ahamed Fareeth", "Talha Khan"])

    # Introduction
    add_heading(doc, "Introduction", 1)
    add_para(
        doc,
        "Transport Layer Security (TLS) is migrating toward post-quantum cryptography (PQC). "
        "Hybrid TLS 1.3 handshakes that negotiate lattice-based key encapsulation (for example "
        "ML-KEM / Kyber) alongside classical ECDH produce larger payloads and longer handshake "
        "times than classical TLS. That behavioral shift creates two operational risks:",
    )
    add_numbered(
        doc,
        [
            "**False alarms** — legacy intrusion-detection rules may flag legitimate PQC "
            "handshakes as suspicious because they look “too large” or “too slow.”",
            "**Missed attacks** — real downgrade, algorithm-mismatch, network-abuse, and "
            "mimicry attacks can hide inside the same large hybrid handshake footprint.",
        ],
    )
    add_para(
        doc,
        "This project builds a **supervised anomaly detector** for hybrid Post-Quantum TLS "
        "sessions. Using only **encrypted-handshake metadata** (sizes, entropy, timing, "
        "negotiated algorithms, connection outcome)—without decrypting application data—we "
        "classify each session as **Normal** or **Anomaly**. We compare three classical models "
        "(Logistic Regression, Random Forest, and XGBoost), tune decision thresholds on "
        "validation F1, evaluate on a held-out test set, and explain predictions with **SHAP**. "
        "An interactive demo (**PQC-TLS Sentinel**) lets an analyst load a test session, inspect "
        "anomaly probability versus a validation-tuned threshold, and view top feature contributions.",
    )
    add_para(doc, "**Project goals**", bold=False)
    add_bullets(
        doc,
        [
            "Detect PQC-TLS anomalies from tabular encrypted metadata.",
            "Handle class imbalance (~12.5% anomalies) with class weighting and threshold tuning.",
            "Prefer high precision (few false positives) while measuring residual false negatives.",
            "Provide global and local explainability suitable for security analysts.",
        ],
    )

    # Data sources
    add_heading(doc, "Data source(s)", 1)
    add_para(
        doc,
        "**Primary source:** CIC-PQC_OAV v1 "
        "(https://www.unb.ca/cic/datasets/pqc-oav-dataset-2025.html) — Post-Quantum Cryptography "
        "Operational Assurance / Verification dataset from the University of New Brunswick "
        "Canadian Institute for Cybersecurity.",
    )
    add_para(
        doc,
        "**Citation (dataset / related work):** Michael O. Mills and Ali A. Ghorbani, "
        "“Beyond Rules: Behavioral Anomaly Detection for Post-Quantum Cryptography Operational "
        "Assurance in TLS,” Journal of Information Security and Applications (under review), 2025.",
    )
    add_para(doc, "**Local project files**")
    add_table(
        doc,
        ["File", "Role"],
        [
            [
                "Dataset/ml_features_and_labels.csv",
                "One row per session: 32 ML features, binary label, official split, taxonomy, ID",
            ],
            [
                "Dataset/scenario_manifest.csv",
                "Scenario metadata (taxonomy_class, subtype, operational_class, …)",
            ],
            [
                "Dataset/raw_sessions.jsonl",
                "Session-level raw records (supporting material)",
            ],
        ],
        col_widths=[3.2, 3.5],
    )
    add_para(doc, "**Scale and labels**")
    add_table(
        doc,
        ["Quantity", "Value"],
        [
            ["Total sessions", "40,010"],
            ["Normal (label = 0)", "35,000 (~87.5%)"],
            ["Anomaly (label = 1)", "5,010 (~12.5%)"],
            ["ML features", "32"],
            ["Official split", "train 24,006 / val 8,002 / test 8,002"],
        ],
        col_widths=[2.5, 4.2],
    )
    add_para(
        doc,
        "Anomalies span multiple scenario subtypes (500 each for most attack/network types; "
        "10 for malformed_keyshare), including algorithm and PKI threats (kem_mismatch, "
        "hybrid_pki, raf_downgrade_overt, raf_alg_mismatch, data_exfil, gray_mimicry), network "
        "stress (high_latency, high_loss, high_jitter_classic), protocol misuse (pqc_over_tls12), "
        "and malformed key shares. Normal traffic is labeled baseline_normal.",
    )
    add_para(
        doc,
        "Feature families include handshake volume (e2c_total_bytes, client/server record lengths, "
        "key-share size), Shannon entropy of Hello headers and early ciphertext, timing "
        "characteristics and flow duration, certificate parse success, one-hot algorithm suite "
        "indicators (e.g. mlkem768, mlkem1024, x25519), TLS version / cipher context, and "
        "connection outcome (Success / Failure / Incomplete).",
    )
    add_figure(
        doc,
        "01_class_imbalance.png",
        "Figure 1. Class imbalance: Normal vs Anomaly counts (~87.5% / 12.5%).",
        width=4.5,
    )

    # Data processing
    add_heading(doc, "Data processing", 1)
    add_para(
        doc,
        "We treat the CIC feature table as the modeling input and keep the authors’ "
        "**official train / validation / test split** (no random re-split). Re-splitting could "
        "leak scenario structure across folds and would make results incomparable to the dataset design.",
    )
    add_para(doc, "**Pipeline steps**")
    add_numbered(
        doc,
        [
            "**Load & validate schema** — require unique session ID, binary labels {0, 1}, and "
            "split values {train, val, test} (src/data.py).",
            "**Feature matrix** — drop metadata columns (label, split, taxonomy, ID); cast remaining columns to float.",
            "**Missing values** — median imputation with missingness indicators "
            "(SimpleImputer strategy=median, add_indicator=True). Entropy and timing fields are the main incomplete columns.",
            "**Scaling (Logistic Regression only)** — StandardScaler after imputation; tree models use raw imputed values.",
            "**Class imbalance** — Logistic Regression and Random Forest use balanced class weights; "
            "XGBoost uses scale_pos_weight = n_neg / n_pos on the training set.",
            "**Threshold selection** — for each model, compute validation anomaly probabilities, "
            "choose the cutoff that maximizes validation F1 via the precision–recall curve, then "
            "freeze that threshold for the test set (avoids optimistic threshold hacking on test).",
            "**Manifest join (analysis / demo)** — join test predictions to scenario_manifest.csv "
            "for subtype recall and demo session cards.",
        ],
    )
    add_para(
        doc,
        "Exploratory analysis (notebook Dataset/PQC_TLS.ipynb and report figures) shows class "
        "imbalance (Figure 1) and separation in handshake size, entropy, and duration between "
        "Normal and Anomaly (Figure 2), supporting a supervised tabular approach rather than a "
        "single hand-written rule.",
    )
    add_figure(
        doc,
        "02_numeric_boxplots.png",
        "Figure 2. Handshake size, entropy, and duration by class.",
        width=6.0,
    )

    # Models
    add_heading(doc, "Model(s)", 1)
    add_para(
        doc,
        "All models are sklearn pipelines trained only on the **train** split "
        "(src/models.py, src/train_and_export.py).",
    )
    add_heading(doc, "1. Logistic Regression (linear baseline)", 2)
    add_bullets(
        doc,
        [
            "Median impute → standardize → LogisticRegression(class_weight=balanced, max_iter=3000).",
            "Interpretable coefficients; strong baseline for roughly linearly separable structure.",
        ],
    )
    add_heading(doc, "2. Random Forest (best overall)", 2)
    add_bullets(
        doc,
        [
            "Median impute → RandomForestClassifier(n_estimators=200, min_samples_leaf=2, "
            "class_weight=balanced_subsample).",
            "Captures nonlinear interactions among size, timing, and crypto-context features.",
            "Selected as **best model by validation F1**.",
        ],
    )
    add_heading(doc, "3. XGBoost (boosted trees)", 2)
    add_bullets(
        doc,
        [
            "Median impute → XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.05, "
            "subsample=0.8, colsample_bytree=0.8, scale_pos_weight=…, tree_method=hist).",
            "Competitive with Random Forest; nearly tied on test metrics.",
        ],
    )
    add_para(
        doc,
        "**Explainability.** For tree models we apply SHAP (TreeExplainer) to produce global "
        "beeswarm / mean-|SHAP| rankings and local waterfall plots for individual sessions "
        "(correct anomaly, false negative, correct normal).",
    )
    add_para(
        doc,
        "**Demo.** Trained pipelines, thresholds, metrics, and sample test sessions are exported "
        "to artifacts/ and served by the FastAPI demo in demo/.",
    )

    # Evaluation
    add_heading(doc, "Evaluation", 1)
    add_para(
        doc,
        "**Protocol.** Fit on train → tune threshold on validation F1 → report metrics on the "
        "held-out **test** set (1,002 anomalies / 8,002 sessions). Primary metrics: Precision, "
        "Recall, F1, PR-AUC, ROC-AUC, false positives (FP), and false negatives (FN).",
    )
    add_heading(doc, "Test-set results", 2)
    add_table(
        doc,
        ["Model", "Thr.", "Prec.", "Rec.", "F1", "PR-AUC", "ROC-AUC", "FP", "FN"],
        [
            ["Logistic Regression", "0.850", "1.000", "0.814", "0.898", "0.931", "0.983", "0", "186"],
            ["Random Forest", "0.832", "1.000", "0.822", "0.903", "0.934", "0.984", "0", "178"],
            ["XGBoost", "0.964", "1.000", "0.819", "0.901", "0.932", "0.983", "0", "181"],
        ],
    )
    add_para(doc, "**Findings**")
    add_bullets(
        doc,
        [
            "All three models achieve **precision = 1.0** on the test set after validation-tuned "
            "thresholds (zero false positives). That is desirable for operations: the detector rarely “cries wolf.”",
            "**Random Forest** is best by validation and test F1 (≈ 0.903), with recall ≈ 82.2% "
            "and ROC-AUC ≈ 0.984.",
            "Residual error is almost entirely **false negatives** (178 missed anomalies for RF). "
            "Confusion matrices (Figure 3) make this pattern clear.",
            "**Subtype recall (RF):** most anomaly subtypes are detected well; the hardest misses "
            "concentrate in hybrid_pki (93 FN) and high_loss (84 FN), with a single "
            "high_jitter_classic miss (Figure 4).",
            "**SHAP (Figures 5–7):** handshake bytes, entropy, duration, and algorithm-suite "
            "indicators dominate global importance. Local waterfalls show that false negatives "
            "often sit near the decision boundary.",
        ],
    )
    add_figure(
        doc,
        "03_confusion_logistic_regression.png",
        "Figure 3a. Test-set confusion matrix — Logistic Regression.",
        width=4.2,
    )
    add_figure(
        doc,
        "03_confusion_random_forest.png",
        "Figure 3b. Test-set confusion matrix — Random Forest (best model).",
        width=4.2,
    )
    add_figure(
        doc,
        "03_confusion_xgboost.png",
        "Figure 3c. Test-set confusion matrix — XGBoost.",
        width=4.2,
    )
    add_figure(
        doc,
        "04_subtype_recall.png",
        "Figure 4. Anomaly recall by scenario subtype (Random Forest).",
        width=5.8,
    )
    add_figure(
        doc,
        "05_shap_summary.png",
        "Figure 5. Global SHAP beeswarm on a test sample.",
        width=5.8,
    )
    add_figure(
        doc,
        "06_shap_mean_abs.png",
        "Figure 6. Top features by mean |SHAP|.",
        width=5.5,
    )
    add_figure(
        doc,
        "07_shap_waterfall_correct_anomaly.png",
        "Figure 7a. Local SHAP waterfall — correctly detected anomaly.",
        width=5.5,
    )
    add_figure(
        doc,
        "07_shap_waterfall_false_negative.png",
        "Figure 7b. Local SHAP waterfall — false negative (missed anomaly).",
        width=5.5,
    )
    add_figure(
        doc,
        "07_shap_waterfall_correct_normal.png",
        "Figure 7c. Local SHAP waterfall — correctly classified normal session.",
        width=5.5,
    )

    # Limitations
    add_heading(doc, "Limitations", 1)
    add_numbered(
        doc,
        [
            "**False-negative subtypes.** High precision comes with incomplete recall on subtle "
            "anomalies (hybrid_pki, high_loss). A deployment needing near-perfect attack coverage "
            "would need cost-sensitive thresholds, ensembling, or subtype-specific detectors.",
            "**Encrypted metadata only.** Features do not include decrypted payloads or full "
            "packet sequences. Attacks that leave size/timing/crypto-context nearly unchanged may be invisible.",
            "**Dataset / lab distribution.** CIC-PQC_OAV scenarios are controlled. Real enterprise "
            "mixes of clients, middleboxes, and partial PQC rollouts may shift feature distributions (domain shift).",
            "**Threshold policy.** Maximizing validation F1 yields a high cutoff and zero test FP "
            "in this run; other operating points (higher recall, lower precision) were not fully "
            "explored in a deployment study.",
            "**Model family.** We focused on classical tabular ML suitable for the course and for "
            "SHAP. Deep sequence models or unsupervised / semi-supervised detectors were out of scope.",
            "**Label taxonomy dependence.** Performance is measured against the dataset’s binary "
            "Normal/Anomaly labels and published subtypes; different operational definitions of "
            "“anomaly” could change both training targets and success criteria.",
        ],
    )

    # Conclusions
    add_heading(doc, "Conclusions", 1)
    add_para(
        doc,
        "Behavioral machine learning on **encrypted hybrid PQC-TLS handshake metadata** can "
        "separate Normal from Anomaly sessions with strong ranking quality (ROC-AUC ≈ 0.98) and, "
        "under a validation-F1 threshold, **perfect test precision**. Among Logistic Regression, "
        "Random Forest, and XGBoost, **Random Forest** performed best (test F1 ≈ 0.903, "
        "recall ≈ 82.2%). SHAP explanations make model decisions auditable for analysts, and the "
        "PQC-TLS Sentinel demo shows how classification and feature attributions can sit in an "
        "operational workflow.",
    )
    add_para(
        doc,
        "The main open challenge is **recall on hard subtypes** that look like normal PQC traffic. "
        "Future work includes cost-sensitive or stacked models for those subtypes, streaming / "
        "online scoring for live TLS monitors, and robustness evaluation under realistic PQC "
        "migration traffic.",
    )
    add_figure(
        doc,
        "09_demo_analyzer.png",
        "Figure 8. PQC-TLS Sentinel demo — live session classification and feature contributions.",
        width=6.0,
    )
    add_figure(
        doc,
        "10_demo_metrics.png",
        "Figure 9. Held-out test metrics table in the demo UI.",
        width=6.0,
    )

    # References
    add_heading(doc, "References", 1)
    add_numbered(
        doc,
        [
            "CIC-PQC_OAV Dataset (2025). University of New Brunswick, Canadian Institute for "
            "Cybersecurity. https://www.unb.ca/cic/datasets/pqc-oav-dataset-2025.html",
            "Michael O. Mills and Ali A. Ghorbani. “Beyond Rules: Behavioral Anomaly Detection "
            "for Post-Quantum Cryptography Operational Assurance in TLS.” Journal of Information "
            "Security and Applications (under review), 2025.",
            "Project repository artifacts: Dataset/PQC_TLS.ipynb, src/, demo/, report/figures/.",
        ],
    )

    doc.save(str(OUT))
    print("Wrote", OUT)
    print("Size MB", round(OUT.stat().st_size / 1e6, 2))


if __name__ == "__main__":
    main()
