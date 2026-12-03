"""Prediction drift, performance against labels, and concept-drift indicators."""

import pandas as pd
import streamlit as st

from components import (api, call, distribution_chart, fmt, metric_history_chart, require_run,
                        selected_model, status_html)

st.title("Predictions & performance")
run = require_run()
report = run.get("report") or {}
statuses = run["statuses"] or {}
model = selected_model()

# --- prediction drift ---------------------------------------------------------------
st.subheader("Prediction drift")
pd_ = report.get("prediction_drift") or {}
st.markdown(status_html(statuses.get("prediction_drift"), "Prediction drift"), unsafe_allow_html=True)
if pd_.get("status") in (None, "not_available", "insufficient_data"):
    st.info(pd_.get("reason") or "Prediction drift was not assessed.")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Positive rate (reference)", fmt(pd_.get("reference_positive_rate"), ".1%"))
    c2.metric("Positive rate (production)", fmt(pd_.get("current_positive_rate"), ".1%"),
              delta=f"{pd_['positive_rate_change'] * 100:+.1f} pts" if pd_.get("positive_rate_change") is not None else None,
              delta_color="off")
    c3.metric("PSI of probabilities", fmt((pd_.get("psi") or {}).get("statistic")))
    c4.metric("KS p-value", fmt((pd_.get("ks") or {}).get("p_value"), ".2e"))
    st.caption(f"Positive class at threshold {pd_.get('threshold')}. An alert needs a shift that is both "
               "statistically significant and material (PSI ≥ 0.10 or a positive-rate change ≥ 5 points). "
               f"Significant: {'yes' if pd_.get('detected') else 'no'} · material: {'yes' if pd_.get('material') else 'no'}.")
    psi_d = (pd_.get("psi") or {}).get("details") or {}
    if psi_d.get("bins"):
        st.altair_chart(distribution_chart(psi_d["bins"], psi_d["reference_proportions"],
                                           psi_d["current_proportions"], "predicted probability (reference deciles)"),
                        width="stretch")

# --- performance -----------------------------------------------------------------------
st.subheader("Performance")
perf = report.get("performance") or {}
st.markdown(status_html(statuses.get("performance"), "Performance"), unsafe_allow_html=True)
if not perf.get("available"):
    st.info(perf.get("reason") or "No labels were available, so performance was not assessed.")
else:
    m = perf["metrics"]
    baseline, changes = perf.get("baseline") or {}, perf.get("changes") or {}
    rows = []
    for name in ("roc_auc", "f1", "recall", "precision", "accuracy", "log_loss"):
        rows.append({"metric": name, "this batch": fmt(m.get(name)), "test-set baseline": fmt(baseline.get(name)),
                     "change": fmt(changes.get(name), "+.4f")})
    left, right = st.columns([3, 2])
    left.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    cm = m.get("confusion_matrix") or {}
    if cm:
        right.markdown(f"**Confusion matrix** (threshold {m.get('threshold')}, {perf['n_labels']:,} labels)")
        right.dataframe(pd.DataFrame({"predicted 0": [cm["tn"], cm["fn"]], "predicted 1": [cm["fp"], cm["tp"]]},
                                     index=["actual 0", "actual 1"]), width="stretch")
    rules = report.get("config", {}).get("performance", {}).get("rules", [])
    if rules:
        st.caption("Alert rules (drop from baseline, warning / critical): "
                   + "; ".join(f"{r[0]} {r[1]} / {r[2]}" for r in rules))

st.markdown("**Performance across runs**")
history = call(api().performance, model["id"])
chart = metric_history_chart(history, model.get("baseline_metrics") or {})
if chart is None:
    st.caption("No labelled runs yet.")
else:
    st.altair_chart(chart)
    st.caption("Orange: metric per labelled run. Dashed blue: test-set baseline.")

# --- concept drift --------------------------------------------------------------------
st.subheader("Concept-drift indicators")
cd = report.get("concept_drift") or {}
st.markdown(status_html(statuses.get("concept_drift"), "Concept drift"), unsafe_allow_html=True)
if not cd.get("available"):
    st.info(cd.get("reason") or "Concept drift was not assessed.")
else:
    st.caption("For each segment: the gap between the observed default rate and the model's mean predicted "
               "probability, compared with the same gap on the reference data. A changed gap suggests the "
               "relationship between features and outcome has moved. These are indicators, not proof.")
    seg = pd.DataFrame([{
        "segment": s["segment"], "n (production)": s["n_current"],
        "observed rate": fmt(s["current_observed_rate"], ".3f"),
        "gap (reference)": fmt(s["reference_gap"], "+.3f"), "gap (production)": fmt(s["current_gap"], "+.3f"),
        "gap change": fmt(s["gap_change"], "+.3f"), "adjusted p": fmt(s["p_value_adjusted"], ".2e"),
        "flagged": "yes" if s["flagged"] else "no",
    } for s in cd.get("segments", [])])
    st.dataframe(seg, hide_index=True, width="stretch")
