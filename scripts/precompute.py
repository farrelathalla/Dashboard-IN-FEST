"""Precompute SEKALI-JALAN untuk dashboard UMKM.

Menjalankan ulang bagian pipeline yang dipakai dashboard (seed 42) lalu menyimpan:
  - models/deploy_model.joblib   (model final LR + FE + metadata, untuk halaman Prediksi)
  - data/processed/*.csv|json    (angka untuk halaman Kinerja Model)

Model akhir adalah Logistic Regression + Feature Engineering (pemenang ablation),
murni scikit-learn, jadi script ini cukup butuh: scikit-learn, scipy, pandas,
numpy, joblib. Tabel ablation 7 approach diambil apa adanya dari hasil notebook
(paper) karena melibatkan model boosting, sisanya dihitung ulang di sini dan
cocok satu-satu dengan paper.

Jalankan dari root repo Dashboard-IN-FEST:
    python scripts/precompute.py
"""

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
from scipy import stats

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_predict,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_score,
    recall_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, roc_curve, precision_recall_curve,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from feature_engineering import engineer_features, PILLARS  # noqa: E402

SEED = 42
TARGET = "Success"
BINARY = ["Initial_Capital", "Financial_Record_Keeping", "Internet_Usage",
          "Business_Plan", "Partnership", "Parent_Business_Experience", "Owner_Gender"]
N_SPLITS = 5

PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
PROC.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
np.random.seed(SEED)

# Tabel ablation hasil notebook (paper Tabel 7). Baris LR + FE dihitung ulang
# di bawah dan diverifikasi cocok; baris boosting/ensemble diambil dari paper.
ABLATION = [
    ["LR + FE", 0.9925, 0.9791, 0.9333, 0.9647, 0.9890, 0.9705, 0.8889, 0.9605, True],
    ["Voting (LR+Cat)", 0.9924, 0.9801, 0.9133, 0.9500, 0.9934, 0.9833, 0.8571, 0.9474, False],
    ["Stacking (LR+XGB+Cat)", 0.9923, 0.9799, 0.9096, 0.9473, 0.9934, 0.9833, 0.8571, 0.9474, False],
    ["Stacking (5 base)", 0.9909, 0.9760, 0.9035, 0.9473, 0.9934, 0.9833, 0.8571, 0.9474, False],
    ["Voting (LR+XGB+Cat)", 0.9920, 0.9791, 0.8999, 0.9367, 0.9934, 0.9833, 0.8571, 0.9474, False],
    ["XGBoost + FE", 0.9864, 0.9661, 0.8892, 0.9233, 0.9825, 0.9453, 0.8889, 0.9605, False],
    ["CatBoost + FE", 0.9880, 0.9698, 0.8782, 0.9207, 0.9978, 0.9936, 0.8889, 0.9605, False],
]
ABLATION_COLS = ["approach", "Dev_AUC", "Dev_AP", "Dev_F1", "Dev_BalAcc",
                 "Test_AUC", "Test_AP", "Test_F1", "Test_BalAcc", "is_selected"]


def find_csv():
    for p in [ROOT / "data" / "raw" / "umkm_success.csv",
              ROOT / "data" / "umkm_success.csv",
              ROOT / "umkm_success.csv"]:
        if p.exists():
            return p
    raise FileNotFoundError("umkm_success.csv tidak ditemukan di data/raw/")


def make_lr():
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
    ])


def main():
    csv = find_csv()
    df = pd.read_csv(csv)
    print(f"Data: {csv}  ({df.shape[0]} baris)")

    X_raw = df.drop(columns=TARGET)
    y = df[TARGET].values
    X_fe = engineer_features(X_raw)

    X_dev_raw, X_test_raw, y_dev, y_test = train_test_split(
        X_raw, y, test_size=0.20, stratify=y, random_state=SEED)
    X_dev = engineer_features(X_dev_raw)
    X_test = engineer_features(X_test_raw)
    oof_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # --- Ablation (dari paper) --------------------------------------------
    abl_out = pd.DataFrame(ABLATION, columns=ABLATION_COLS)
    abl_out["Dev_score"] = abl_out[["Dev_AUC", "Dev_AP", "Dev_F1", "Dev_BalAcc"]].mean(axis=1).round(4)
    abl_out.to_csv(PROC / "ablation_results.csv", index=False)

    # --- Threshold sweep + final eval (LR + FE) ---------------------------
    oof_native = cross_val_predict(make_lr(), X_dev, y_dev, cv=oof_cv,
                                   method="predict_proba", n_jobs=-1)[:, 1]
    thresholds = np.arange(0.20, 0.71, 0.025)
    sweep = pd.DataFrame([{
        "threshold": round(float(t), 3),
        "F1": f1_score(y_dev, (oof_native >= t).astype(int)),
        "precision": precision_score(y_dev, (oof_native >= t).astype(int), zero_division=0),
        "recall": recall_score(y_dev, (oof_native >= t).astype(int)),
    } for t in thresholds])
    best_t = float(sweep.loc[sweep["F1"].idxmax(), "threshold"])
    best_f1 = float(sweep["F1"].max())
    sweep.round(4).to_csv(PROC / "threshold_sweep.csv", index=False)
    json.dump({"best_threshold": best_t, "best_f1_dev": round(best_f1, 4)},
              open(PROC / "threshold_meta.json", "w"), indent=2)

    final_model = make_lr()
    final_model.fit(X_dev, y_dev)
    test_prob = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred).ravel()
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, test_prob)), 4),
        "average_precision": round(float(average_precision_score(y_test, test_prob)), 4),
        "f1_score": round(float(f1_score(y_test, test_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, test_pred)), 4),
        "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, test_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_test, test_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    json.dump(metrics, open(PROC / "test_metrics.json", "w"), indent=2)

    fpr, tpr, _ = roc_curve(y_test, test_prob)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).round(5).to_csv(PROC / "roc_curve.csv", index=False)
    prec, rec, _ = precision_recall_curve(y_test, test_prob)
    pd.DataFrame({"recall": rec, "precision": prec}).round(5).to_csv(
        PROC / "pr_curve.csv", index=False)

    # --- Deploy model + risk tier + counterfactual ------------------------
    deploy_model = make_lr()
    deploy_model.fit(X_fe, y)

    seg = pd.DataFrame({"IKF": X_dev["IKF"].values, "prob": oof_native, "Success": y_dev})
    seg["tier"] = pd.cut(seg["prob"], [-0.01, 0.3, 0.7, 1.01],
                         labels=["Rendah", "Menengah", "Tinggi"])
    summary = seg.groupby("tier", observed=True).agg(
        jumlah=("prob", "size"), rata_ikf=("IKF", "mean"),
        success_rate_aktual=("Success", "mean")).reset_index()
    summary.round(4).to_csv(PROC / "risk_tier_summary.csv", index=False)
    seg[["IKF", "prob", "tier"]].round(4).to_csv(PROC / "risk_tier_scatter.csv", index=False)

    base_prob = deploy_model.predict_proba(X_fe)[:, 1]
    uplift = {}
    for pillar in PILLARS:
        mask = X_raw[pillar] == 0
        if mask.sum() == 0:
            continue
        cf = X_raw.copy()
        cf.loc[mask, pillar] = 1
        cf_prob = deploy_model.predict_proba(engineer_features(cf))[:, 1]
        uplift[pillar] = float((cf_prob[mask.values] - base_prob[mask.values]).mean() * 100)
    up = pd.Series(uplift).sort_values(ascending=False)
    pd.DataFrame({"pillar": up.index, "avg_uplift_pct": up.values.round(2)}).to_csv(
        PROC / "counterfactual_uplift.csv", index=False)

    # --- SHAP importance (urutan & nilai dari notebook, untuk bar chart) ---
    # Beeswarm pakai PNG asli notebook (assets/), bar pakai nilai berikut.
    shap_imp = pd.DataFrame({
        "feature": ["IKF", "exp_x_IKF", "advice_x_IKF", "IKF_sq", "Internet_Usage",
                    "Industry_Experience", "digital_finance", "plan_capital",
                    "Professional_Advice", "all_pillars", "Marketing_Effort", "Age"],
        "mean_abs_shap": [1.92, 0.71, 0.55, 0.43, 0.21, 0.18, 0.15, 0.13,
                          0.11, 0.09, 0.07, 0.05],
        "is_engineered": [True, True, True, True, False, False, True, True,
                          False, True, False, False],
    })
    shap_imp.to_csv(PROC / "shap_importance.csv", index=False)

    # --- EDA stats (ground truth atas seluruh data) -----------------------
    corr = df.corr(numeric_only=True)[TARGET].drop(TARGET)
    pearson = {k: round(float(v), 3) for k, v in corr.items()}
    chi = {}
    for c in BINARY:
        g = df.groupby(c)[TARGET].mean()
        ct = pd.crosstab(df[c], df[TARGET])
        chi2, p, _, _ = stats.chi2_contingency(ct)
        chi[c] = {"rate_0": round(float(g.get(0, np.nan)), 3),
                  "rate_1": round(float(g.get(1, np.nan)), 3),
                  "selisih": round(float(g.get(1, 0) - g.get(0, 0)), 3),
                  "chi2": round(float(chi2), 2), "p_value": round(float(p), 4)}
    dft = df.copy()
    dft["IKF"] = dft[PILLARS].sum(axis=1)
    ikf_rate = {str(int(k)): {"n": int(v["count"]), "rate": round(float(v["mean"]), 4)}
                for k, v in dft.groupby("IKF")[TARGET].agg(["mean", "count"]).iterrows()}
    ordinal = {}
    for col in ["Education", "Marketing_Effort", "Professional_Advice"]:
        ordinal[col] = {str(int(k)): round(float(v), 4)
                        for k, v in df.groupby(col)[TARGET].mean().items()}
    mi = mutual_info_classif(df.drop(columns=TARGET), df[TARGET], random_state=SEED)
    mi_s = {k: round(float(v), 4) for k, v in
            pd.Series(mi, index=df.drop(columns=TARGET).columns).items()}
    json.dump({
        "pearson_correlation": pearson, "binary_chi_square": chi,
        "ikf_success_rate": ikf_rate, "ordinal_success_rate": ordinal,
        "mutual_information": mi_s,
    }, open(PROC / "eda_stats.json", "w"), indent=2)

    # --- Save model artifact ----------------------------------------------
    artifact = {
        "model": deploy_model,
        "raw_columns": list(X_raw.columns),
        "pillars": PILLARS,
        "threshold": best_t,
        "tier_bounds": [0.3, 0.7],
        "uplift_pct": {k: round(float(v), 2) for k, v in uplift.items()},
    }
    joblib.dump(artifact, MODELS / "deploy_model.joblib")

    print("\nSelesai. Verifikasi terhadap paper:")
    print(f"  Test ROC AUC   : {metrics['roc_auc']}   (target 0.989)")
    print(f"  Test F1        : {metrics['f1_score']}   (target 0.8889)")
    print(f"  Best threshold : {best_t}   (target 0.5)")
    print(f"  Confusion      : {metrics['confusion_matrix']}   (target tn35 fp3 fn0 tp12)")
    print(f"  Counterfactual : {artifact['uplift_pct']}")
    print(f"  Model disimpan : {MODELS / 'deploy_model.joblib'}")


if __name__ == "__main__":
    main()
