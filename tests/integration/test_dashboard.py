"""Dashboard tests with Streamlit's AppTest against the real API (in-process).

The dashboard gets an ApiClient wrapping FastAPI's TestClient through session
state, so every page runs end to end: API, services, database and engine.
"""

import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.integration.test_api import client, env, registered  # noqa: E402,F401  (fixtures)

DASHBOARD = Path(__file__).resolve().parents[2] / "dashboard"
sys.path.insert(0, str(DASHBOARD))
from client import ApiClient  # noqa: E402

API = "/api/v1"


@pytest.fixture(scope="module")
def seeded(client, registered):  # noqa: F811
    ids = registered
    for scenario, magnitude, seed in (("no_drift", 0.0, 1), ("limit_bal_increase", 0.3, 2)):
        r = client.post(f"{API}/simulations", json={
            "model_id": ids["model_id"], "reference_dataset_id": ids["reference_id"], "scenario_id": scenario,
            "magnitude": magnitude, "n": 500, "seed": seed, "with_labels": True})
        assert r.status_code == 201, r.text
    return ids


def app(client) -> AppTest:  # noqa: F811
    at = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=60)
    at.session_state["api"] = ApiClient(client=client)
    return at


def no_errors(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption] + [w.value for w in at.warning]
    return "\n".join(str(p) for p in parts)


def test_overview_shows_latest_run_and_simulated_banner(client, seeded):  # noqa: F811
    at = app(client).run()
    no_errors(at)
    assert at.title[0].value == "Overview"
    assert "Simulated data" in text(at)
    assert "Data drift" in text(at)
    history = at.dataframe[0].value
    assert len(history) >= 2 and "overall" in history.columns
    # Status is conveyed with an icon and a label, never colour alone.
    assert history["overall"].str.contains("Healthy|Warning|Critical|Not assessed").all()


@pytest.mark.parametrize("page,title", [
    ("views/features.py", "Data quality & drift"),
    ("views/performance.py", "Predictions & performance"),
    ("views/simulation.py", "Simulation lab"),
    ("views/alerts.py", "Alerts & reports"),
])
def test_every_page_renders(client, seeded, page, title):  # noqa: F811
    at = app(client).run()
    at.switch_page(page).run()
    no_errors(at)
    assert at.title[0].value == title


def test_feature_page_flags_the_injected_feature(client, seeded):  # noqa: F811
    at = app(client).run()  # the latest run is the limit_bal drift batch
    at.switch_page("views/features.py").run()
    table = at.dataframe[-1].value
    flagged = table.loc[table["drift detected"] == "yes", "feature"].tolist()
    assert "limit_bal" in flagged


def test_simulation_lab_runs_a_scenario(client, seeded):  # noqa: F811
    at = app(client).run()
    at.switch_page("views/simulation.py").run()
    at.selectbox(key="scenario").select("age_increase").run()
    at.button[0].click().run()
    no_errors(at)
    assert "Result" in [h.value for h in at.subheader]
    assert at.session_state["run_id"] == at.session_state["last_simulation"]


def test_alert_can_be_acknowledged(client, seeded):  # noqa: F811
    at = app(client).run()
    at.switch_page("views/alerts.py").run()
    before = client.get(f"{API}/alerts", params={"status": "open"}).json()["total"]
    assert before > 0
    ack = next(b for b in at.button if b.label == "Acknowledge")
    ack.click().run()
    no_errors(at)
    after = client.get(f"{API}/alerts", params={"status": "open"}).json()["total"]
    assert after == before - 1


def test_run_deep_link_selects_that_run(client, seeded):  # noqa: F811
    oldest = client.get(f"{API}/monitoring/results", params={"model_id": seeded["model_id"]}).json()["items"][-1]
    at = app(client)
    at.query_params["run"] = oldest["id"]
    at.run()
    no_errors(at)
    assert at.session_state["run_id"] == oldest["id"]
    assert oldest["id"][:8] in text(at)
