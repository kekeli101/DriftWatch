"""Overview: current status per dimension and the run history."""

import pandas as pd
import streamlit as st

from components import md, api, call, selected_model, selected_run, status_row, status_text, run_header

st.title("Overview")
model = selected_model()
if model is None:
    st.info("Register a model to begin: `python scripts/bootstrap.py` registers the baseline model and reference v1.")
    st.stop()

runs = call(api().runs, model["id"], limit=200)
if not runs["items"]:
    st.info("No monitoring runs yet. Submit a production batch through the API "
            "(`POST /api/v1/monitoring/run`) or try the Simulation lab.")
    st.stop()

items = runs["items"]
ids = [r["id"] for r in items]
if st.session_state.get("run_id") not in ids:
    st.session_state.run_id = ids[0]


def _label(run_id: str) -> str:
    r = next(x for x in items if x["id"] == run_id)
    return (f"{str(r['started_at'])[:16].replace('T', ' ')} · {r.get('monitoring_window') or '–'} · "
            f"{status_text(r['overall_status'])} · run {r['id'][:8]}")


st.selectbox("Monitoring run", ids, key="run_id", format_func=_label,
             help="The run shown on every page. Defaults to the most recent.")
run = selected_run()
run_header(run)
report = run.get("report") or {}

if run["execution_status"] != "completed":
    st.error(f"This run did not complete: {run.get('error') or run['execution_status']}")
    st.stop()

status_row(run["statuses"] or {})
st.caption("Each dimension is assessed independently. *Not assessed* means the run had too little "
           "data (for example no labels yet) and is never counted as healthy.")

c1, c2, c3, c4 = st.columns(4)
dq = report.get("data_quality") or {}
dd = report.get("data_drift") or {}
perf = report.get("performance") or {}
c1.metric("Rows in batch", f"{dq.get('n_rows', 0):,}")
c2.metric("Features flagged", f"{len(dd.get('drifted_features', []))} / {dd.get('n_tested', 0)}")
c3.metric("Labels available", f"{perf.get('n_labels', 0):,}" if perf.get("available") else "none")
c4.metric("Alerts", run["n_alerts"])

if report.get("alerts"):
    st.subheader("Alerts from this run")
    for a in report["alerts"]:
        st.markdown(f"- {status_text(a['severity'])} — **{a['category'].replace('_', ' ')}**: {md(a['description'])}")

st.subheader(f"Run history ({runs['total']})")
history = pd.DataFrame([{
    "started (UTC)": str(r["started_at"])[:19].replace("T", " "),
    "window": r.get("monitoring_window") or "–",
    "overall": status_text(r["overall_status"]),
    **{k: status_text((r["statuses"] or {}).get(k)) for k in
       ("data_quality", "data_drift", "prediction_drift", "performance", "concept_drift")},
    "alerts": r["n_alerts"],
    "run": r["id"][:8],
} for r in items])
st.dataframe(history, hide_index=True, width="stretch")
