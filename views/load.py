import pandas as pd
import streamlit as st

from dm import airline, data, ui

ui.header("Data collection", "Bring your own file or start with a demo dataset.")
if airline.available():
    with st.container(border=True):
        st.subheader("✈️ Airline Passenger Satisfaction")
        st.caption("The project dataset (training file, 103,904 passengers).")
        if st.button("Load airline data", type="primary"):
            ui.set_data(airline.load(), "Airline satisfaction")
            st.rerun()
left, right = st.columns(2)
with left:
    st.subheader("Upload")
    file = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls", "txt"])
    if file and st.button("Use this file", type="primary"):
        try:
            ui.set_data(data.load_file(file, file.name), file.name)
            st.rerun()
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
with right:
    st.subheader("Demo datasets")
    demo = st.selectbox("Dataset", list(data.DEMOS))
    st.caption("The antibiogram is randomly generated. Its results have no medical meaning.")
    if st.button("Load demo"):
        ui.set_data(data.DEMOS[demo](), demo)
        st.rerun()

if "df" in st.session_state:
    df = st.session_state.df
    st.divider()
    score, profile = ui.quality_score(df)
    cards = st.columns(4)
    with cards[0]: ui.metric_card("Rows", f"{len(df):,}", "Loaded records")
    with cards[1]: ui.metric_card("Columns", f"{df.shape[1]:,}", "Available variables")
    with cards[2]: ui.metric_card("Missing cells", f"{int(df.isna().sum().sum()):,}", f"{df.isna().mean().mean()*100:.1f}% overall")
    with cards[3]: ui.metric_card("Data quality", f"{score}%", "Health index")

    tabs = st.tabs(["Preview", "Column profile", "Validation"])
    with tabs[0]:
        st.dataframe(df.head(100), use_container_width=True)
    with tabs[1]:
        st.dataframe(profile, hide_index=True, use_container_width=True)
        ui.download(profile, "column-profile.csv", "Download column profile")
    with tabs[2]:
        duplicate_count = int(df.duplicated().sum())
        empty_columns = int((df.isna().mean() >= 1).sum())
        single_value_columns = int((df.nunique(dropna=False) <= 1).sum())
        memory_mb = df.memory_usage(deep=True).sum() / 1024 / 1024
        v1, v2, v3 = st.columns(3)
        with v1:
            ui.metric_card("Duplicate rows", f"{duplicate_count:,}", "Exact matching records")
        with v2:
            ui.metric_card("Empty columns", f"{empty_columns}", "Fully missing")
        with v3:
            ui.metric_card("Memory", f"{memory_mb:.2f} MB", "Approximate size")

        if duplicate_count:
            st.warning(f"{duplicate_count:,} duplicate rows may affect class balance and model accuracy.")
        if empty_columns:
            st.warning("One or more columns contain no values and can usually be removed.")
        if single_value_columns:
            st.info(f"{single_value_columns} column(s) have only one value and provide little predictive signal.")
        if not duplicate_count and not empty_columns:
            st.success("Basic structural validation passed.")
