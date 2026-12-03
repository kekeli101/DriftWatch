"""Simulation lab: generate a drifted batch from the holdout and monitor it."""

import streamlit as st

from components import md, api, call, selected_model, status_row, status_text

st.title("Simulation lab")
st.warning("Everything produced here is **simulated**: batches are drawn from the untouched production "
           "holdout and modified on purpose. Runs are stored and labelled as simulated so they are never "
           "mistaken for real traffic.", icon="🧪")

model = selected_model()
reference_id = st.session_state.get("reference_id")
if model is None or reference_id is None:
    st.info("A registered model and reference dataset are needed. Run `python scripts/bootstrap.py`.")
    st.stop()

scenarios = call(api().scenarios)
by_id = {s["scenario_id"]: s for s in scenarios}
sid = st.selectbox("Scenario", list(by_id), key="scenario", format_func=lambda i: f"{i} ({by_id[i]['category'].replace('_', ' ')})")
sc = by_id[sid]
st.caption(sc["description"] + ".")

with st.form("simulate"):
    c1, c2, c3 = st.columns(3)
    if len(sc["magnitudes"]) > 1:
        magnitude = c1.select_slider(f"Magnitude ({sc['magnitude_label']})", options=sc["magnitudes"],
                                     value=sc["magnitudes"][len(sc["magnitudes"]) // 2])
    else:
        magnitude = sc["magnitudes"][0]
        c1.text_input("Magnitude", value="not applicable", disabled=True)
    n = c2.number_input("Rows", min_value=50, max_value=20000, value=1000, step=250)
    seed = c3.number_input("Seed", min_value=0, value=0, step=1, help="Same seed, same batch.")
    with_labels = st.checkbox("Include outcome labels (enables performance and concept-drift checks)",
                              value=sc["category"] == "concept_drift")
    submitted = st.form_submit_button("Generate batch and run monitoring", type="primary")

if submitted:
    with st.spinner("Generating batch and running monitoring…"):
        run = call(api().simulate, model_id=model["id"], reference_dataset_id=reference_id, scenario_id=sid,
                   magnitude=float(magnitude), n=int(n), seed=int(seed), with_labels=with_labels)
    st.session_state.run_id = run["id"]
    st.session_state.last_simulation = run["id"]

last = st.session_state.get("last_simulation")
if last:
    run = call(api().run, last)
    report = run.get("report") or {}
    st.subheader("Result")
    st.caption(f"Run `{run['id'][:8]}`, now selected on every page. Expected dimension for this scenario: "
               f"**{sc['category'].replace('_', ' ')}**.")
    status_row(run["statuses"] or {})
    for a in report.get("alerts", []):
        st.markdown(f"- {status_text(a['severity'])} — **{a['category'].replace('_', ' ')}**: {md(a['description'])}")
    if not report.get("alerts"):
        st.caption("No alerts were raised.")
