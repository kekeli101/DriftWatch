"""Data quality and feature (data) drift for the selected run."""

import pandas as pd
import streamlit as st

from components import distribution_chart, fmt, psi_chart, require_run, status_html

st.title("Data quality & drift")
run = require_run()
report = run.get("report") or {}
cfg = report.get("config", {}).get("drift", {})

st.subheader("Data quality")
dq = report.get("data_quality") or {}
st.markdown(status_html((run["statuses"] or {}).get("data_quality"), "Data quality")
            + f" &nbsp; validation outcome **{dq.get('status', '–')}** on {dq.get('n_rows', 0):,} rows",
            unsafe_allow_html=True)
issues = dq.get("issues") or []
if issues:
    st.dataframe(pd.DataFrame(issues), hide_index=True, width="stretch")
else:
    st.caption("No schema or quality issues found.")
if dq.get("status") == "rejected":
    st.error("The batch was rejected by the quality gate, so drift detection was not run on it.")
    st.stop()

st.subheader("Feature drift")
dd = report.get("data_drift") or {}
features = dd.get("features") or []
if not features:
    st.info(dd.get("reason") or "No feature-drift results in this run.")
    st.stop()
st.markdown(status_html((run["statuses"] or {}).get("data_drift"), "Data drift")
            + f" &nbsp; {len(dd.get('drifted_features', []))} of {dd.get('n_tested', 0)} features flagged "
            f"(KS for numerical, chi-square for categorical, Benjamini–Hochberg at α = {dd.get('alpha')})",
            unsafe_allow_html=True)
st.caption("A feature is flagged when its adjusted p-value is at or below α. PSI is shown as an effect "
           "size; the dashed lines mark the moderate and high PSI levels.")
st.altair_chart(psi_chart(features, cfg.get("psi_moderate", 0.1), cfg.get("psi_high", 0.25)),
                width="stretch", height=max(260, 26 * len(features) + 60))

table = pd.DataFrame([{
    "feature": f["feature"], "type": f["kind"], "test": f["method"],
    "statistic": fmt(f["statistic"]), "p-value": fmt(f["p_value"], ".2e"),
    "adjusted p": fmt(f["p_value_adjusted"], ".2e"), "effect size": fmt(f["effect_size"]),
    "PSI": fmt(f["psi"]), "PSI level": f.get("psi_level") or "–",
    "drift detected": "yes" if f["drift_detected"] else "no",
    "note": f.get("reason") or "",
} for f in sorted(features, key=lambda f: (not f["drift_detected"], -(f["psi"] or 0)))])
st.dataframe(table, hide_index=True, width="stretch")

st.subheader("Distribution comparison")
names = [f["feature"] for f in sorted(features, key=lambda f: -(f["psi"] or 0))]
name = st.selectbox("Feature", names, help="Sorted by PSI, largest first.")
f = next(x for x in features if x["feature"] == name)
psi_details = (f.get("details") or {}).get("psi") or {}
if psi_details.get("bins"):
    title = "reference-quantile bin" if f["kind"] == "numerical" else "category"
    st.altair_chart(distribution_chart(psi_details["bins"], psi_details["reference_proportions"],
                                       psi_details["current_proportions"], title), width="stretch")
    test = (f.get("details") or {}).get("test") or {}
    if test.get("discrete_warning"):
        st.caption("This numerical feature takes few distinct values, so the KS p-value is conservative.")
    if test.get("merged_categories"):
        st.caption(f"Rare categories merged for the chi-square test: {test['merged_categories']}")
else:
    st.info(f.get("reason") or "No binned distribution is available for this feature.")
