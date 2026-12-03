"""DriftWatch dashboard (Streamlit).

Run:
    streamlit run dashboard/app.py

Environment:
    DRIFTWATCH_API_URL   base URL of the API (default http://127.0.0.1:8000)
    DRIFTWATCH_API_KEY   API key, if the API requires one

The dashboard reads everything through the REST API. It never imports the
detection engine and performs no statistical computation (spec section 5.3).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import streamlit as st  # noqa: E402

from components import api, call  # noqa: E402

st.set_page_config(page_title="DriftWatch", page_icon="📉", layout="wide")


def sidebar() -> None:
    st.sidebar.title("DriftWatch")
    client = api()
    health = None
    try:
        health = client.health()
    except Exception as exc:  # noqa: BLE001 - show any connection problem in the UI
        st.sidebar.error(f"API unreachable: {exc}")
    if health:
        ok = health["status"] == "ok"
        st.sidebar.caption(f"API {health['version']} · database {health['database']}" + ("" if ok else " ⚠"))
    if not health:
        st.stop()

    models = call(client.models)
    if not models:
        st.sidebar.info("No model registered. Run `python scripts/bootstrap.py`.")
        st.session_state.pop("model", None)
        return
    labels = {m["id"]: f"{m['name']} {m['version']}" for m in models}
    ids = list(labels)
    current = st.session_state.get("model", {}).get("id")
    model_id = st.sidebar.selectbox("Model", ids, index=ids.index(current) if current in ids else 0,
                                    format_func=labels.get)
    if current is not None and current != model_id:
        st.session_state.pop("run_id", None)
        st.session_state.pop("reference_id", None)
    st.session_state.model = next(m for m in models if m["id"] == model_id)

    refs = call(client.datasets, model_id, "reference")
    if refs:
        ref_ids = [d["id"] for d in refs]
        cur_ref = st.session_state.get("reference_id")
        st.session_state.reference_id = st.sidebar.selectbox(
            "Reference dataset", ref_ids, index=ref_ids.index(cur_ref) if cur_ref in ref_ids else 0,
            format_func=lambda i: next(f"{d['name']} ({d['row_count']:,} rows)" for d in refs if d["id"] == i))
    else:
        st.session_state.pop("reference_id", None)
        st.sidebar.warning("No reference dataset registered for this model.")


pages = [
    st.Page(str(HERE / "views" / "overview.py"), title="Overview", icon="🏠", default=True),
    st.Page(str(HERE / "views" / "features.py"), title="Data quality & drift", icon="📊"),
    st.Page(str(HERE / "views" / "performance.py"), title="Predictions & performance", icon="🎯"),
    st.Page(str(HERE / "views" / "simulation.py"), title="Simulation lab", icon="🧪"),
    st.Page(str(HERE / "views" / "alerts.py"), title="Alerts & reports", icon="🔔"),
]
nav = st.navigation(pages)
# Deep link: ?run=<monitoring run id> selects that run (applied once per session).
if "run" in st.query_params and st.session_state.get("_linked_run") != st.query_params["run"]:
    st.session_state.run_id = st.session_state._linked_run = st.query_params["run"]
sidebar()
nav.run()
