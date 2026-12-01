from pathlib import Path

import streamlit as st

from dm import ui

ui.header("Methodology & reproducibility", "Document the protocol, leakage controls and evidence behind every result.")

root = Path(__file__).resolve().parents[1]
methodology = (root / "docs" / "METHODOLOGY.md").read_text(encoding="utf-8")
data_dictionary = (root / "docs" / "DATA_DICTIONARY.md").read_text(encoding="utf-8")

protocol, data, reproducibility = st.tabs(["Protocol", "Data dictionary", "Reproduce"])

with protocol:
    st.markdown("""
### Scientific workflow

1. **Collection** — load the raw training and test files.
2. **Cleaning** — remove identifiers, harmonise categories and create traceable features.
3. **Split** — keep `test.csv` unseen until final evaluation.
4. **Preprocessing** — fit imputation and scaling only on training data.
5. **Selection** — compare models with stratified cross-validation.
6. **Validation** — use the validation split for threshold and imbalance decisions.
7. **Final test** — report held-out performance once.
""")
    st.success("No final-test rows are used for model selection or preprocessing-statistics fitting.")
    st.warning("Survey associations do not establish causality. Recommendations require external validation.")

with data:
    st.markdown(data_dictionary)

with reproducibility:
    st.markdown(methodology)
    st.download_button("Download methodology (Markdown)", methodology, "METHODOLOGY.md", "text/markdown")
