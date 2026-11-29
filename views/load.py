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

    tabs = st.tabs(["Preview", "Column profile"])
    with tabs[0]:
        st.dataframe(df.head(100), use_container_width=True)
    with tabs[1]:
        st.dataframe(profile, hide_index=True, use_container_width=True)
        ui.download(profile, "column-profile.csv", "Download column profile")
