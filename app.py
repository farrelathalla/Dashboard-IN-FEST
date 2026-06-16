"""Dashboard Prediksi Keberhasilan UMKM berbasis Indeks Kesiapan Formalisasi.

Controller: navigasi tiga tombol horizontal di atas, tanpa sidebar.
"""

import streamlit as st

from src import styling as S

st.set_page_config(page_title="Dashboard UMKM", layout="wide",
                   initial_sidebar_state="collapsed")
S.inject_css()

pages = [
    st.Page("views/eda.py", title="Eksplorasi Data", default=True),
    st.Page("views/model.py", title="Kinerja Model"),
    st.Page("views/predict.py", title="Prediksi UMKM"),
]

nav = st.navigation(pages, position="hidden")

# Bar navigasi horizontal sendiri (tombol), bukan sidebar
st.markdown('<div class="topnav">', unsafe_allow_html=True)
cols = st.columns([1.5, 1.4, 1.4, 5], gap="small")
for i, p in enumerate(pages):
    active = p.url_path == nav.url_path
    if cols[i].button(p.title, key=f"nav_{i}", use_container_width=True,
                      type="primary" if active else "secondary"):
        if not active:
            st.switch_page(p)
st.markdown('</div>', unsafe_allow_html=True)

nav.run()
