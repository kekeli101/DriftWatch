"""Alert management and report downloads."""

import pandas as pd
import streamlit as st

from components import md, api, call, selected_model, selected_run, status_text

st.title("Alerts & reports")
model = selected_model()
if model is None:
    st.info("No model registered.")
    st.stop()

c1, c2 = st.columns(2)
status = c1.selectbox("Status", ["open", "acknowledged", "resolved", "all"])
severity = c2.selectbox("Severity", ["all", "critical", "warning"])
alerts = call(api().alerts, model_id=model["id"], status=None if status == "all" else status,
              severity=None if severity == "all" else severity)
items = alerts["items"]
st.caption(f"{alerts['total']} matching alerts. Alerts recommend action; nothing is retrained automatically.")

if items:
    df = pd.DataFrame([{
        "created (UTC)": str(a["created_at"])[:19].replace("T", " "), "severity": status_text(a["severity"]),
        "type": a["alert_type"].replace("_", " "), "description": a["description"],
        "features": ", ".join(a["affected_features"]), "status": a["status"], "alert": a["id"][:8],
    } for a in items])
    st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download alerts (CSV)", df.to_csv(index=False).encode(), "driftwatch_alerts.csv", "text/csv")

    for a in items:
        with st.expander(f"{status_text(a['severity'])} · {a['alert_type'].replace('_', ' ')} · {md(a['description'][:90])}"):
            st.markdown(f"**Suggested action:** {md(a['suggested_action'])}")
            st.markdown(f"Status **{a['status']}** · run `{a['monitoring_run_id'][:8]}` · alert `{a['id']}`")
            st.json(a["evidence"], expanded=False)
            b1, b2, b3 = st.columns(3)
            for col, target, label in ((b1, "acknowledged", "Acknowledge"), (b2, "resolved", "Resolve"),
                                       (b3, "open", "Reopen")):
                if a["status"] != target and col.button(label, key=f"{target}-{a['id']}"):
                    call(api().set_alert_status, a["id"], target)
                    st.rerun()
else:
    st.info("No alerts match these filters.")

st.subheader("Report for the selected run")
run = selected_run()
if run is None:
    st.caption("No monitoring runs yet.")
else:
    st.caption(f"Run `{run['id'][:8]}` · window {run.get('monitoring_window') or '–'} · overall "
               f"{status_text(run['overall_status'])}" + (" · simulated data" if (run.get('report') or {}).get('simulated') else ""))
    d1, d2 = st.columns(2)
    d1.download_button("Download report (Markdown)", call(api().export, run["id"], "markdown"),
                       f"driftwatch_report_{run['id'][:8]}.md", "text/markdown")
    d2.download_button("Download report (JSON)", call(api().export, run["id"], "json"),
                       f"driftwatch_report_{run['id'][:8]}.json", "application/json")
