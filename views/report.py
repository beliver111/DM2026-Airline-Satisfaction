from datetime import date
from html import escape
import json

import streamlit as st

from dm import ui

ui.header("Knowledge representation", "Gather your results into one report.")
df = ui.require_data()


def table(frame):
    return frame.to_html(index=False, border=0, float_format="%.3f")


notes = st.text_area("Your interpretation (what did you learn, what are the limits?)", height=160)

quality_score, quality_profile = ui.quality_score(df)
a, b, c = st.columns(3)
with a:
    ui.metric_card("Dataset quality", f"{quality_score}%", "Completeness & duplicates")
with b:
    ui.metric_card("Missing cells", f"{int(df.isna().sum().sum()):,}", "Across the workspace")
with c:
    ui.metric_card("Duplicate rows", f"{int(df.duplicated().sum()):,}", "Exact duplicates")

snapshot = {
    "generated": date.today().isoformat(),
    "dataset": st.session_state["name"],
    "rows": len(df),
    "columns": df.shape[1],
    "quality_score": quality_score,
    "cleaning_log": st.session_state.get("log", []),
    "interpretation": notes,
}
if r := st.session_state.get("results"):
    snapshot["classification"] = {
        "target": r["target"],
        "features": r["features"],
        "balancing": r["balancing"],
        "leaderboard": r["table"].fillna("").to_dict(orient="records"),
    }
if c := st.session_state.get("clusters"):
    snapshot["clustering"] = {"algorithm": c["name"], "metrics": c["metrics"]}
if (rules := st.session_state.get("rules")) is not None and not rules.empty:
    snapshot["association_rules"] = rules.head(20).fillna("").to_dict(orient="records")
st.download_button("Download project snapshot (JSON)", json.dumps(snapshot, indent=2, default=str),
                    "project-snapshot.json", "application/json", use_container_width=True)

parts = [f"<h1>Data mining report</h1><p>{date.today():%d %B %Y} · {escape(st.session_state['name'])}</p>",
         f"<h2>Data</h2><p>{len(df)} rows, {df.shape[1]} columns.</p>"]
if st.session_state.get("log"):
    parts.append("<h2>Cleaning</h2><ul>" + "".join(f"<li>{escape(l)}</li>" for l in st.session_state.log) + "</ul>")
parts.append("<h2>Descriptive statistics</h2>" + df.describe().to_html(border=0, float_format="%.2f")
             if not df.select_dtypes("number").empty else "")
if r := st.session_state.get("results"):
    parts.append(f"<h2>Classification of {escape(r['target'])}</h2><p>Features: {escape(', '.join(r['features']))}. "
                 f"Imbalance handling: {r['balancing']}.</p>" + table(r["table"]))
if c := st.session_state.get("clusters"):
    metrics = "".join(f"<li>{k}: {v:.3f}</li>" for k, v in c["metrics"].items())
    parts.append(f"<h2>Clustering with {c['name']}</h2><ul>{metrics}</ul>")
if (rules := st.session_state.get("rules")) is not None and not rules.empty:
    parts.append("<h2>Top association rules</h2>" + table(rules.head(10)))
if notes:
    parts.append(f"<h2>Interpretation</h2><p>{escape(notes).replace(chr(10), '<br>')}</p>")
style = ("<style>:root{color-scheme:light}body{font-family:Inter,Segoe UI,system-ui,sans-serif;max-width:960px;margin:40px auto;padding:24px 28px;color:#172033;background:#f8fafc}"
         "h1{font-size:2.2rem;margin-bottom:.25rem}h1,h2{color:#312e81}h2{margin-top:2rem;border-bottom:1px solid #e2e8f0;padding-bottom:.45rem}"
         "table{border-collapse:collapse;width:100%;margin:.8rem 0;background:white;box-shadow:0 5px 18px rgba(30,41,59,.06)}"
         "th{background:#eef2ff;color:#3730a3}td,th{border-bottom:1px solid #e2e8f0;padding:9px 12px;text-align:right}td:first-child,th:first-child{text-align:left}"
         "li{margin:.35rem 0}@media print{body{background:white;margin:0;max-width:none}table{box-shadow:none}h2{break-after:avoid}}</style>")
html = f"<!doctype html><meta charset='utf-8'>{style}{''.join(parts)}"
if st.download_button("Download HTML report", html, "report.html", "text/html", type="primary"):
    st.session_state.report_generated = True
    st.toast("Report generated successfully", icon="✅")
st.caption("Open it in a browser and print to PDF if needed.")
st.html("".join(parts))
