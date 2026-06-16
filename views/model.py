"""Halaman Kinerja Model (proof of result, statis)."""

from pathlib import Path

import streamlit as st

from src import styling as S
from src import charts as C
from src.data_loader import load_csv, load_json

ASSETS = Path(__file__).resolve().parents[1] / "assets"

abl = load_csv("ablation_results.csv")
sweep = load_csv("threshold_sweep.csv")
thr_meta = load_json("threshold_meta.json")
metrics = load_json("test_metrics.json")
roc = load_csv("roc_curve.csv")
pr = load_csv("pr_curve.csv")
shap_imp = load_csv("shap_importance.csv")
risk_sum = load_csv("risk_tier_summary.csv")
risk_sc = load_csv("risk_tier_scatter.csv")
cf = load_csv("counterfactual_uplift.csv")

S.page_title("Kinerja Model", "Bukti hasil: model dipilih lewat ablasi, teruji jujur, dan bisa ditindaklanjuti")

# ============================ TEMA 1 =======================================
S.group_bar("Performa Model")

S.row_title("Studi ablasi tujuh pendekatan")
t1, t2 = st.columns([1.35, 1])
with t1:
    show = abl.copy()
    show["approach"] = show.apply(
        lambda r: r["approach"] + "  (terpilih)" if r["is_selected"] else r["approach"], axis=1)
    cols = ["approach", "Dev_AUC", "Dev_F1", "Dev_BalAcc", "Test_AUC", "Test_F1", "Test_BalAcc"]
    sty = show[cols].style.format({c: "{:.4f}" for c in cols[1:]}).apply(
        lambda r: ["background-color: #E4EFE9; font-weight:700" if show.loc[r.name, "is_selected"]
                   else "" for _ in r], axis=1)
    st.dataframe(sty, hide_index=True, use_container_width=True, height=290)
with t2:
    st.plotly_chart(C.ablation_grouped(abl, "Dev_AUC", "Test_AUC", "ROC AUC"),
                    use_container_width=True, config={"displayModeBar": False})
st.plotly_chart(C.ablation_grouped(abl, "Dev_F1", "Test_F1", "F1 kelas berhasil"),
                use_container_width=True, config={"displayModeBar": False})

st.write("")
S.row_title("Ambang keputusan")
d1, d2 = st.columns([1.7, 1])
with d1:
    st.plotly_chart(C.threshold_line(sweep, thr_meta["best_threshold"]),
                    use_container_width=True, config={"displayModeBar": False})
with d2:
    S.kpi_card("Threshold terpilih", str(thr_meta["best_threshold"]).replace(".", ","),
               "Maksimasi F1 pada Dev out-of-fold")
    st.write("")
    S.kpi_card("F1 Dev di threshold", str(thr_meta["best_f1_dev"]).replace(".", ","),
               "Dipakai apa adanya pada test")

st.write("")
S.row_title("Hasil pada held-out test (50 UMKM)")
m = st.columns(6)
mvals = [("ROC AUC", metrics["roc_auc"]), ("Avg Precision", metrics["average_precision"]),
         ("F1 berhasil", metrics["f1_score"]), ("Balanced Acc", metrics["balanced_accuracy"]),
         ("Precision", metrics["precision"]), ("Recall", metrics["recall"])]
for col, (lab, val) in zip(m, mvals):
    with col:
        S.kpi_card(lab, f"{val:.3f}".replace(".", ","), "")
cc1, cc2, cc3 = st.columns([1, 1, 1])
with cc1:
    norm = st.toggle("Row-normalized", value=False, key="cm_norm")
    st.plotly_chart(C.confusion_heat(metrics["confusion_matrix"], normalized=norm),
                    use_container_width=True, config={"displayModeBar": False})
with cc2:
    st.plotly_chart(C.roc_curve_fig(roc, metrics["roc_auc"]),
                    use_container_width=True, config={"displayModeBar": False})
with cc3:
    st.plotly_chart(C.pr_curve_fig(pr, metrics["average_precision"]),
                    use_container_width=True, config={"displayModeBar": False})

# ============================ TEMA 2 =======================================
S.group_bar("Interpretasi Model")

S.row_title("Kontribusi fitur (SHAP)")
i1, i2 = st.columns(2)
with i1:
    st.plotly_chart(C.shap_bar(shap_imp), use_container_width=True,
                    config={"displayModeBar": False})
with i2:
    bee = ASSETS / "shap_beeswarm.png"
    if bee.exists():
        st.image(str(bee), use_container_width=True)

# ============================ TEMA 3 =======================================
S.group_bar("Aksi dan Rekomendasi")

S.row_title("Segmentasi tingkat risiko")
rs1, rs2 = st.columns([1, 1.4])
with rs1:
    badge = {"Rendah": S.NEGATIVE, "Menengah": "#D9A441", "Tinggi": S.PRIMARY}
    for _, r in risk_sum.iterrows():
        color = badge.get(r["tier"], S.GRAY)
        st.markdown(
            f'<div class="card" style="margin-bottom:8px">'
            f'<span class="pill" style="background:{color}1A; color:{color}">Tier {r["tier"]}</span><br>'
            f'<div class="card-value">{int(r["jumlah"])} <span style="font-size:0.9rem; '
            f'color:{S.MUTED}">UMKM</span></div>'
            f'<div class="card-sub">Rata-rata IKF {r["rata_ikf"]:.2f}  '
            f'·  success rate aktual {r["success_rate_aktual"]*100:.1f}%</div></div>',
            unsafe_allow_html=True)
with rs2:
    st.plotly_chart(C.risk_scatter(risk_sc), use_container_width=True,
                    config={"displayModeBar": False})

st.write("")
S.row_title("Simulasi intervensi counterfactual")
cf1, cf2 = st.columns([1.5, 1])
with cf1:
    st.plotly_chart(C.counterfactual_bar(cf), use_container_width=True,
                    config={"displayModeBar": False})
with cf2:
    top = cf.sort_values("avg_uplift_pct", ascending=False).iloc[0]
    S.kpi_card("Dampak tertinggi", top["pillar"],
               f"Rata-rata +{top['avg_uplift_pct']:.1f}% peluang pada usaha yang belum memenuhinya")
