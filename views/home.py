import streamlit as st

from dm import ui

ui.header("Data Mining Studio", "Turn raw data into clear, defensible decisions.")
ui.workflow_status()

if "df" in st.session_state:
    df = st.session_state.df
    score, _ = ui.quality_score(df)
    a, b, c, d = st.columns(4)
    with a:
        ui.metric_card("Dataset", st.session_state["name"][:18], "Active workspace")
    with b:
        ui.metric_card("Rows", f"{len(df):,}", f"{df.shape[1]} variables")
    with c:
        ui.metric_card("Quality score", f"{score}%", "Completeness & uniqueness")
    with d:
        completed = sum(bool(st.session_state.get(k)) for k in ("log", "results", "clusters", "rules"))
        ui.metric_card("Analysis steps", f"{completed}/3", "Outputs generated")
else:
    st.info("👋 Welcome. Load a CSV, Excel file, or a demo dataset to start your workspace.")

if "df" in st.session_state:
    df = st.session_state.df
    missing_share = df.isna().mean().mean()
    duplicate_share = df.duplicated().mean()
    recommendations = []
    if missing_share > 0:
        recommendations.append("Cleaning: missing values are present and should be reviewed before modelling.")
    if duplicate_share > 0:
        recommendations.append("Cleaning: duplicate rows were detected and can be removed safely.")
    if df.shape[1] > 30:
        recommendations.append("Modelling: consider selecting only relevant features to reduce dimensionality.")
    if not recommendations:
        recommendations.append("This dataset has a strong starting structure; continue with exploration and preprocessing.")

    st.markdown('<div class="dm-enter dm-delay-1" style="margin:.15rem 0 1rem;color:var(--muted);font-weight:700;letter-spacing:.08em;text-transform:uppercase;font-size:.76rem">Recommended next steps</div>', unsafe_allow_html=True)
    for recommendation in recommendations:
        st.markdown(f'<div class="dm-enter dm-delay-2" style="padding:.75rem 1rem;margin:.45rem 0;border-left:4px solid #6366F1;border-radius:10px;background:var(--surface);">✨ {recommendation}</div>', unsafe_allow_html=True)

st.markdown('<div class="dm-enter dm-delay-1" style="margin:.15rem 0 1rem;color:var(--muted);font-weight:700;letter-spacing:.08em;text-transform:uppercase;font-size:.76rem">Your workflow</div>', unsafe_allow_html=True)

steps = [
    ("1", "Collect", "Upload CSV or Excel, or explore a built-in demo dataset.", "upload_file"),
    ("2", "Prepare", "Clean, impute, encode and scale while preventing leakage.", "tune"),
    ("3", "Explore", "Understand distributions, outliers and relationships.", "monitoring"),
    ("4", "Mine", "Build classifiers, clusters and association rules.", "hub"),
    ("5", "Evaluate", "Compare metrics, curves, folds and search results.", "analytics"),
    ("6", "Share", "Present findings and export a polished report.", "description"),
]

for row_index in range(2):
    cols = st.columns(3)
    for col, (number, title, text, icon) in zip(cols, steps[row_index * 3:(row_index + 1) * 3]):
        with col:
            with st.container(border=True):
                st.markdown(f'<div class="dm-enter dm-delay-{row_index + 1}" style="display:flex;align-items:center;justify-content:space-between;margin-bottom:.35rem"><span style="display:grid;place-items:center;width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,#6366F1,#8B5CF6);color:white;font-weight:800">{number}</span><span style="color:#6366F1;font-size:1.35rem">•</span></div>', unsafe_allow_html=True)
                st.subheader(title)
                st.write(text)

st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
cta_left, cta_right = st.columns(2)
with cta_left:
    st.page_link("views/load.py", label="Load your first dataset", icon=":material/upload_file:", use_container_width=True)
with cta_right:
    st.page_link("views/insights.py", label="Explore the airline study", icon=":material/flight:", use_container_width=True)
