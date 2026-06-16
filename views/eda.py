"""Halaman Eksplorasi Data (EDA interaktif)."""

import streamlit as st

from src import styling as S
from src import charts as C
from src.data_loader import load_raw_data, load_eda_stats, apply_filters, PILLARS

df = load_raw_data()
stats = load_eda_stats()

S.page_title("Eksplorasi Data", "Siapa yang berhasil, faktor apa yang menentukan, dan temuan inti IKF")

col_left, col_right = st.columns([1, 3.05], gap="medium")

# ---- Kolom kiri: filter + KPI ---------------------------------------------
with col_left:
    S.section_bar("Atur Filter")
    success_status = st.segmented_control(
        "Status", ["Semua", "Berhasil", "Tidak Berhasil"], default="Semua",
        key="f_status") or "Semua"
    ikf_range = st.slider("Rentang IKF", 0, 4, (0, 4), key="f_ikf")
    pillars_selected = st.multiselect("Pilar wajib terpenuhi", PILLARS, default=[], key="f_pillars")
    exp_range = st.slider("Pengalaman industri (tahun)", 0, 20, (0, 20), key="f_exp")

    fdf = apply_filters(df, success_status, ikf_range, pillars_selected, exp_range)

    S.section_bar("Informasi Umum")
    n = len(fdf)
    sr = (fdf["Success"].mean() * 100) if n else 0
    n_succ = int(fdf["Success"].sum())
    k1, k2 = st.columns(2)
    with k1:
        S.kpi_card("Total UMKM", f"{n}", "Subset terfilter")
    with k2:
        S.kpi_card("Success rate", f"{sr:.1f}%".replace(".", ","), f"{n_succ} berhasil")
    k3, k4 = st.columns(2)
    with k3:
        S.kpi_card("Imbalance", "3 : 1", "Gagal : berhasil", accent="neg")
    with k4:
        S.kpi_card("Korelasi IKF", "0,671", "Tertinggi")
    S.kpi_card("Atribut tunggal terkuat", "Business_Plan",
               "Korelasi Pearson 0,362 terhadap keberhasilan")

# ---- Kolom kanan: 3 baris -------------------------------------------------
with col_right:
    S.row_title("Siapa UMKM yang berhasil dan yang gagal")
    r1a, r1b, r1c = st.columns(3)
    with r1a:
        nf = int((fdf["Success"] == 0).sum())
        ns = int((fdf["Success"] == 1).sum())
        st.plotly_chart(C.donut(nf, ns), use_container_width=True,
                        config={"displayModeBar": False})
    with r1b:
        st.plotly_chart(C.grouped_hist(fdf, "Age", nbins=12), use_container_width=True,
                        config={"displayModeBar": False})
    with r1c:
        st.plotly_chart(C.grouped_hist(fdf, "Industry_Experience", nbins=12),
                        use_container_width=True, config={"displayModeBar": False})

    S.row_title("Faktor apa yang paling menentukan")
    r2a, r2b = st.columns([2, 1.4])
    with r2a:
        st.plotly_chart(C.corr_bar(stats["pearson_correlation"]), use_container_width=True,
                        config={"displayModeBar": False})
    with r2b:
        st.plotly_chart(C.diverging_bar(stats["binary_chi_square"]), use_container_width=True,
                        config={"displayModeBar": False})

    S.row_title("Temuan inti: Indeks Kesiapan Formalisasi")
    r3a, r3b = st.columns([2, 1.4])
    with r3a:
        st.plotly_chart(C.ikf_bar(fdf if len(fdf) else df, ikf_range), use_container_width=True,
                        config={"displayModeBar": False})
    with r3b:
        tab1, tab2, tab3 = st.tabs(["Professional_Advice", "Marketing_Effort", "Education"])
        with tab1:
            st.plotly_chart(C.ordinal_line(df, "Professional_Advice", 7),
                            use_container_width=True, config={"displayModeBar": False})
        with tab2:
            st.plotly_chart(C.ordinal_line(df, "Marketing_Effort", 7),
                            use_container_width=True, config={"displayModeBar": False})
        with tab3:
            st.plotly_chart(C.ordinal_line(df, "Education", 5),
                            use_container_width=True, config={"displayModeBar": False})
