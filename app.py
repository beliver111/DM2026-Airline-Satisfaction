                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        """Data Mining Studio. Run with:  streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
from dm import ui

st.set_page_config(page_title="Data Mining Studio", page_icon="⛏️", layout="wide", initial_sidebar_state="expanded")

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

ui.apply_theme()


def page(file, title, icon, **kw):
    return st.Page(f"views/{file}.py", title=title, icon=f":material/{icon}:", **kw)


nav = st.navigation({
    "Start": [page("home", "Home", "home", default=True), page("load", "Data", "upload_file"),
              page("insights", "Airline results", "flight")],
    "Prepare": [page("clean", "Cleaning", "cleaning_services"), page("explore", "Exploration", "monitoring"),
                page("preprocess", "Preprocessing", "tune")],
    "Mine": [page("classify", "Classification", "category"), page("cluster", "Clustering", "bubble_chart"),
             page("rules", "Association rules", "hub")],
    "Share": [page("report", "Report", "description")],
})

with st.sidebar:
    st.html('<div class="sidebar-brand"><strong>Data Mining Studio</strong><span>Interactive analysis workspace</span></div>')
    st.markdown("### Workspace")
    dark = st.toggle("Dark mode", key="dark_mode")
    if dark:
        ui.apply_theme()

    if "df" in st.session_state:
        st.markdown("---")
        df = st.session_state.df
        st.markdown(f"**Current dataset**  ")
        st.caption(st.session_state["name"])
        st.progress(min(100, max(8, int(df.notna().mean().mean() * 100))), text=f"{len(df):,} rows · {df.shape[1]} columns")
        if st.button("Reset workspace", use_container_width=True):
            ui.reset_workspace()
            st.rerun()
    else:
        st.markdown("---")
        st.caption("No dataset loaded")

nav.run()
