"""Palet warna, CSS, dan helper tampilan untuk dashboard UMKM.

Satu sumber gaya untuk semua halaman. Skema hijau/teal untuk berhasil dan
signifikan, terakota pudar untuk gagal dan tidak signifikan, abu netral untuk
sisanya. Font Poppins. Tanpa ikon, tanpa emoji, teks seperlunya.
"""

import streamlit as st

PRIMARY = "#2E7D5B"
PRIMARY_SOFT = "#7FB79B"
PRIMARY_FAINT = "#E4EFE9"
NEGATIVE = "#C0653A"
NEGATIVE_SOFT = "#E0A88F"
GRAY = "#9AA5A0"
GRAY_SOFT = "#CFD6D2"
INK = "#1E2A25"
MUTED = "#6B7670"
PANEL = "#F4F6F5"
BORDER = "#E2E7E4"
CARD_BG = "#FFFFFF"

TIER_COLORS = {"Rendah": NEGATIVE, "Menengah": "#D9A441", "Tinggi": PRIMARY}

PLOT_FONT = "Poppins, system-ui, sans-serif"


def base_layout(height=300, title=None, legend=True):
    """Layout Plotly standar: bersih, grid tipis, font seragam.

    Kunci `title` hanya ditambahkan kalau memang ada judul, supaya Plotli tidak
    pernah menerima title None (yang sebelumnya muncul sebagai teks undefined).
    """
    lay = dict(
        height=height,
        margin=dict(l=10, r=14, t=(34 if title else 12), b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=PLOT_FONT, size=12, color=INK),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, linecolor=BORDER),
        hoverlabel=dict(font_size=12, font_family=PLOT_FONT),
        colorway=[PRIMARY, NEGATIVE, GRAY, PRIMARY_SOFT, "#D9A441"],
    )
    if title:
        lay["title"] = dict(text=title, font=dict(size=13, color=INK), x=0, xanchor="left")
    if legend:
        lay["legend"] = dict(orientation="h", yanchor="bottom", y=1.0,
                             xanchor="right", x=1, font=dict(size=11),
                             bgcolor="rgba(0,0,0,0)")
    else:
        lay["showlegend"] = False
    return lay


def inject_css():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

        html, body, .stApp, [class*="css"], button, input, select, textarea {{
            font-family: 'Poppins', system-ui, sans-serif !important;
        }}
        .stApp {{ background: {PANEL}; }}

        /* Buang kotak putih header bawaan, sisakan navigasi atas */
        [data-testid="stHeader"] {{ background: transparent; height: 0; }}
        [data-testid="stToolbar"], #MainMenu, footer {{ display: none; }}
        [data-testid="stSidebar"], [data-testid="stSidebarNav"],
        [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] {{ display: none; }}

        .block-container {{ padding-top: 1.0rem; padding-bottom: 2rem; max-width: 1520px; }}

        /* Navigasi atas (st.navigation position=top) */
        [data-testid="stNavSectionHeader"] {{ display: none; }}

        h1, h2, h3, h4 {{ color: {INK}; letter-spacing: -0.01em; }}

        .page-title {{ font-size: 1.55rem; font-weight: 700; color: {INK}; margin: 0 0 0.1rem 0; }}
        .page-sub {{ font-size: 0.9rem; color: {MUTED}; margin: 0 0 0.9rem 0; }}

        .sec-bar {{
            background: {PRIMARY}; color: #fff; font-weight: 600; font-size: 0.95rem;
            padding: 7px 14px; border-radius: 7px; margin: 0.5rem 0 0.7rem 0;
        }}
        .sec-row {{
            color: {INK}; font-weight: 600; font-size: 1.02rem;
            border-left: 4px solid {PRIMARY}; padding-left: 10px;
            margin: 0.4rem 0 0.6rem 0;
        }}
        .grp-bar {{
            background: linear-gradient(90deg, {PRIMARY}, {PRIMARY_SOFT});
            color: #fff; font-weight: 700; font-size: 1.0rem;
            padding: 9px 16px; border-radius: 8px; margin: 1.1rem 0 0.8rem 0;
        }}

        .card {{
            background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 12px;
            padding: 15px 17px; height: 100%;
            box-shadow: 0 1px 3px rgba(30,42,37,0.04); transition: box-shadow .15s ease;
        }}
        .card:hover {{ box-shadow: 0 5px 16px rgba(30,42,37,0.08); }}
        .card-label {{ font-size: 0.7rem; color: {MUTED}; font-weight: 600;
            text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }}
        .card-value {{ font-size: 1.95rem; font-weight: 700; color: {INK}; line-height: 1.05; }}
        .card-sub {{ font-size: 0.74rem; color: {MUTED}; margin-top: 5px; }}

        .pill {{ display: inline-block; padding: 2px 11px; border-radius: 999px;
            font-size: 0.66rem; font-weight: 600; letter-spacing: 0.04em;
            text-transform: uppercase; margin-bottom: 7px; }}

        .panel {{
            background: {CARD_BG}; border: 1px solid {BORDER}; border-radius: 12px;
            padding: 14px 16px; margin-bottom: 8px; box-shadow: 0 1px 3px rgba(30,42,37,0.04);
        }}
        .panel-title {{ font-size: 0.85rem; font-weight: 600; color: {INK}; margin-bottom: 3px; }}
        .note {{ font-size: 0.82rem; color: {MUTED}; line-height: 1.45; }}

        /* Bar navigasi tombol */
        .topnav {{ margin-bottom: 0.4rem; }}
        .stButton > button {{
            border-radius: 9px; font-weight: 600; font-size: 0.9rem;
            border: 1px solid {BORDER}; padding: 0.45rem 0.6rem; box-shadow: none;
        }}
        .stButton > button[kind="secondary"] {{ background: {CARD_BG}; color: {INK}; }}
        .stButton > button[kind="secondary"]:hover {{ border-color: {PRIMARY}; color: {PRIMARY}; }}

        [data-testid="stMetricValue"] {{ font-size: 1.7rem; }}
        .stPlotlyChart {{ background: {CARD_BG}; border: 1px solid {BORDER};
            border-radius: 12px; padding: 6px 8px; box-shadow: 0 1px 3px rgba(30,42,37,0.04); }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_title(title, subtitle=""):
    st.markdown(f'<div class="page-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)


def section_bar(text):
    st.markdown(f'<div class="sec-bar">{text}</div>', unsafe_allow_html=True)


def group_bar(text):
    st.markdown(f'<div class="grp-bar">{text}</div>', unsafe_allow_html=True)


def row_title(text):
    st.markdown(f'<div class="sec-row">{text}</div>', unsafe_allow_html=True)


def kpi_card(label, value, sub="", accent=None):
    """Kartu KPI bersih dan seragam, tanpa garis aksen di tepi."""
    st.markdown(
        f'<div class="card"><div class="card-label">{label}</div>'
        f'<div class="card-value">{value}</div>'
        f'<div class="card-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def stat_card(label, value, sub="", color=INK, tag=None, tag_color=None):
    """Kartu dengan nilai berwarna dan pill opsional, untuk status atau tier."""
    pill = ""
    if tag:
        tc = tag_color or color
        pill = (f'<span class="pill" style="background:{tc}1A; color:{tc}">{tag}</span><br>')
    st.markdown(
        f'<div class="card">{pill}<div class="card-label">{label}</div>'
        f'<div class="card-value" style="color:{color}">{value}</div>'
        f'<div class="card-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)
