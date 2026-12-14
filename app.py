import streamlit as st

st.set_page_config(page_title="DryEye Analytics", page_icon="assets/logo_icon.svg", layout="wide", initial_sidebar_state="expanded")

from components.sidebar import build_pages, render_sidebar, source_panel  # noqa: E402
from components.theme import inject_css  # noqa: E402
from utils.data_loader import DataLoadError, load_analytics  # noqa: E402

try:
    st.logo("assets/logo.svg", icon_image="assets/logo_icon.svg", size="large")
except Exception:  
    pass
inject_css()
pg = st.navigation(build_pages(), position="sidebar")
source_panel()          
try:
    with st.spinner("Memuat data hasil perhitungan…"):
        data = load_analytics()
except DataLoadError as e:
    st.error(f"Gagal memuat data: {e}")
    st.stop()
render_sidebar(data)
pg.run()
