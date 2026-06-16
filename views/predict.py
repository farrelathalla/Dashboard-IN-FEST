"""Halaman Prediksi UMKM (inference profil baru + rekomendasi)."""

import pandas as pd
import streamlit as st

from src import styling as S
from src import charts as C
from src.data_loader import load_model
from src.feature_engineering import engineer_features

PILLAR_LABEL = {
    "Business_Plan": "Rencana bisnis",
    "Initial_Capital": "Kecukupan modal",
    "Internet_Usage": "Pemakaian internet",
    "Financial_Record_Keeping": "Pembukuan",
}

S.page_title("Prediksi UMKM", "Masukkan profil usaha, dapatkan peluang keberhasilan dan pilar prioritas")

art = load_model()
if art is None:
    st.error("Model belum tersedia. Jalankan `python scripts/precompute.py` untuk "
             "menghasilkan models/deploy_model.joblib, lalu muat ulang halaman ini.")
    st.stop()

model = art["model"]
raw_cols = art["raw_columns"]
pillars = art["pillars"]
t_lo, t_hi = art["tier_bounds"]

col_in, col_out = st.columns([1, 1.5], gap="large")

# ---- Input ----------------------------------------------------------------
with col_in:
    S.section_bar("Profil UMKM")
    with st.form("profil"):
        a, b = st.columns(2)
        with a:
            age = st.slider("Usia pemilik", 18, 60, 35)
            edu = st.selectbox("Pendidikan", [1, 2, 3, 4, 5], index=2,
                               format_func=lambda x: {1: "SD", 2: "SMP", 3: "SMA",
                                                      4: "Sarjana", 5: "Pascasarjana"}[x])
            ind = st.slider("Pengalaman industri (tahun)", 0, 20, 8)
            adv = st.slider("Frekuensi konsultasi profesional", 1, 7, 4)
            mkt = st.slider("Usaha pemasaran", 1, 7, 4)
            gender = st.radio("Jenis kelamin", [0, 1], horizontal=True,
                              format_func=lambda x: "Perempuan" if x == 0 else "Laki-laki")
        with b:
            cap = st.toggle("Modal awal memadai", value=False)
            fin = st.toggle("Pembukuan baik", value=False)
            net = st.toggle("Memakai internet", value=False)
            plan = st.toggle("Punya rencana bisnis", value=False)
            partner = st.toggle("Punya kemitraan", value=False)
            parent = st.toggle("Orang tua pernah berbisnis", value=False)
        submitted = st.form_submit_button("Hitung prediksi", use_container_width=True, type="primary")

profile = {
    "Age": age, "Education": edu, "Initial_Capital": int(cap),
    "Financial_Record_Keeping": int(fin), "Internet_Usage": int(net),
    "Business_Plan": int(plan), "Marketing_Effort": mkt, "Partnership": int(partner),
    "Parent_Business_Experience": int(parent), "Industry_Experience": ind,
    "Owner_Gender": gender, "Professional_Advice": adv,
}

row = pd.DataFrame([profile])[raw_cols]
feat = engineer_features(row)
prob = float(model.predict_proba(feat)[:, 1][0])

if prob >= t_hi:
    tier, tcolor, verdict = "Tinggi", S.PRIMARY, "Aman"
elif prob >= t_lo:
    tier, tcolor, verdict = "Menengah", "#D9A441", "Di ambang"
else:
    tier, tcolor, verdict = "Rendah", S.NEGATIVE, "Perlu dibenahi"

ikf = int(feat["IKF"].iloc[0])
missing = [p for p in pillars if profile[p] == 0]

# Counterfactual hidup untuk UMKM ini: efek memenuhi tiap pilar yang kurang
uplift = {}
for p in missing:
    cf_row = row.copy()
    cf_row[p] = 1
    cf_prob = float(model.predict_proba(engineer_features(cf_row))[:, 1][0])
    uplift[PILLAR_LABEL[p]] = (cf_prob - prob) * 100

# ---- Output ---------------------------------------------------------------
with col_out:
    S.section_bar("Hasil Penilaian")
    g1, g2 = st.columns([1.1, 1])
    with g1:
        st.plotly_chart(C.gauge(prob, art["threshold"]), use_container_width=True,
                        config={"displayModeBar": False})
    with g2:
        st.markdown(
            f'<div class="card">'
            f'<span class="pill" style="background:{tcolor}1A; color:{tcolor}">Tier {tier}</span><br>'
            f'<div class="card-value" style="color:{tcolor}">{verdict}</div>'
            f'<div class="card-sub">Peluang {prob*100:.1f}%</div></div>',
            unsafe_allow_html=True)
        st.write("")
        st.markdown(
            f'<div class="card"><div class="card-label">Pilar terpenuhi</div>'
            f'<div class="card-value">{ikf} <span style="font-size:0.9rem; color:{S.MUTED}">'
            f'dari 4</span></div>'
            f'<div class="card-sub">Ambang lonjakan peluang ada di tiga pilar</div></div>',
            unsafe_allow_html=True)

    S.section_bar("Insight dan Rekomendasi")
    if not missing:
        st.markdown(
            f'<div style="font-size:0.98rem; color:{S.INK}; font-weight:500">'
            "Keempat pilar formalisasi sudah terpenuhi. Profil ada di kelompok paling siap, "
            "tinggal dijaga konsistensinya.</div>", unsafe_allow_html=True)
    else:
        up = dict(sorted(uplift.items(), key=lambda kv: kv[1], reverse=True))
        prioritas = list(up.keys())[0]
        if verdict == "Aman":
            lead = "Profil sudah kuat. Lengkapi pilar yang masih kurang untuk mengamankan posisi."
        elif verdict == "Di ambang":
            lead = f"Profil di wilayah ambang. Prioritas pertama: {prioritas}."
        else:
            lead = f"Fondasi belum cukup. Paling mendesak dibenahi: {prioritas}."
        st.markdown(
            f'<div style="font-size:0.98rem; color:{S.INK}; font-weight:500; margin-bottom:8px">'
            f'{lead}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([1.4, 1])
        with c1:
            st.plotly_chart(C.uplift_bar_single(uplift), use_container_width=True,
                            config={"displayModeBar": False})
        with c2:
            for p in pillars:
                if profile[p] == 0:
                    st.markdown(
                        f'<div class="card" style="margin-bottom:6px; padding:10px 13px">'
                        f'<div class="panel-title">{PILLAR_LABEL[p]}</div>'
                        f'<div class="card-sub" style="color:{S.NEGATIVE}; font-weight:600">'
                        f'+{uplift[PILLAR_LABEL[p]]:.1f}% peluang bila dipenuhi</div></div>',
                        unsafe_allow_html=True)
                else:
                    st.markdown(
                        f'<div class="card" style="margin-bottom:6px; padding:10px 13px">'
                        f'<div class="panel-title">{PILLAR_LABEL[p]}</div>'
                        f'<div class="card-sub" style="color:{S.PRIMARY}; font-weight:600">'
                        f'sudah terpenuhi</div></div>',
                        unsafe_allow_html=True)
