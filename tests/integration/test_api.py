"""End-to-end API tests on a temporary database and synthetic model.

Covers the integration workflow of spec section 15.2: register model and
reference data, submit production data, run monitoring (validation, detection,
report, persistence, alerts), and retrieve history. It also checks persistence
across an application restart.
"""

import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from driftwatch import config
from driftwatch.api.main import create_app
from driftwatch.config import ApiSettings
from driftwatch.database.models import Base
from driftwatch.database.session import make_engine
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA as SCHEMA
from driftwatch.modeling.artifacts import artifact_dir, save_model_artifact
from driftwatch.modeling.evaluation import classification_metrics
from driftwatch.modeling.train import build_model_pipeline, predict_proba_positive
from tests.conftest import make_canonical_frame

API = "/api/v1"
ARTIFACT = "versions/test_model-1.0.0"


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
            for row in df.to_dict(orient="records")]


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("api")
    models_dir = root / "models"
    train = make_canonical_frame(3000, seed=20)
    test = make_canonical_frame(1000, seed=21)
    pipe = build_model_pipeline("logistic_regression", SCHEMA, ("sex",), config.CATEGORY_MERGES, 0)
    pipe.fit(train, train["default_next_month"])
    metrics = classification_metrics(test["default_next_month"].to_numpy(), predict_proba_positive(pipe, test))
    save_model_artifact(pipe, {
        "model_name": "test_model", "model_version": "1.0.0", "algorithm": "logistic_regression",
        "schema": {"name": SCHEMA.name, "version": SCHEMA.version}, "decision_threshold": 0.5,
        "excluded_features": ["sex"], "metrics": {"test": metrics},
    }, artifact_dir(models_dir, "test_model", "1.0.0"))
    source = root / "holdout.csv"
    make_canonical_frame(2000, seed=22).to_csv(source, index=False)
    # DRIFTWATCH_TEST_DATABASE_URL runs these tests on another database (CI uses
    # PostgreSQL). Its tables are dropped first so every module starts clean.
    database_url = os.environ.get("DRIFTWATCH_TEST_DATABASE_URL") or f"sqlite:///{root / 'db.sqlite'}"
    if os.environ.get("DRIFTWATCH_TEST_DATABASE_URL"):
        engine = make_engine(database_url)
        Base.metadata.drop_all(engine)
        engine.dispose()
    settings = ApiSettings(
        database_url=database_url, storage_dir=root / "store",
        models_dir=models_dir, api_key=None, max_rows_per_request=10_000, simulation_source=source,
    )
    return {"settings": settings, "reference": train, "model": pipe}


@pytest.fixture(scope="module")
def client(env):
    with TestClient(create_app(env["settings"])) as c:
        yield c


@pytest.fixture(scope="module")
def registered(client, env):
    m = client.post(f"{API}/models", json={"artifact_location": ARTIFACT})
    assert m.status_code == 201, m.text
    model_id = m.json()["id"]
    r = client.post(f"{API}/datasets/reference", json={
        "model_id": model_id, "name": "reference v1", "records": records(env["reference"])})
    assert r.status_code == 201, r.text
    return {"model_id": model_id, "reference_id": r.json()["id"]}


def submit_and_run(client, ids, df, **extra):
    p = client.post(f"{API}/datasets/production", json={"model_id": ids["model_id"], "name": "batch", "records": records(df), **extra})
    assert p.status_code == 201, p.text
    r = client.post(f"{API}/monitoring/run", json={
        "model_id": ids["model_id"], "reference_dataset_id": ids["reference_id"],
        "production_dataset_id": p.json()["id"], "monitoring_window": "2026-W49"})
    return r


# --- health and models ---------------------------------------------------------

def test_health(client):
    r = client.get(f"{API}/health")
    assert r.status_code == 200 and r.json()["database"] == "ok"


def test_model_registration(client, registered):
    m = client.get(f"{API}/models/{registered['model_id']}").json()
    assert m["name"] == "test_model" and m["version"] == "1.0.0"
    assert m["excluded_features"] == ["sex"] and "roc_auc" in m["baseline_metrics"]
    assert len(m["schema_definition"]["features"]) == 25
    assert any(x["id"] == registered["model_id"] for x in client.get(f"{API}/models").json())


def test_duplicate_model_registration_conflicts(client, registered):
    r = client.post(f"{API}/models", json={"artifact_location": ARTIFACT})
    assert r.status_code == 409 and r.json()["error"]["code"] == "conflict"


@pytest.mark.parametrize("location", ["../../etc", "/etc", "versions/missing-0.0.1"])
def test_model_registration_refuses_paths_outside_models_dir(client, location):
    r = client.post(f"{API}/models", json={"artifact_location": location})
    assert r.status_code == 422


def test_unknown_model_404(client):
    r = client.get(f"{API}/models/9999")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


# --- datasets -----------------------------------------------------------------

def test_reference_must_pass_validation_and_include_target(client, registered, env):
    bad = env["reference"].drop(columns="age")
    r = client.post(f"{API}/datasets/reference", json={"model_id": registered["model_id"], "name": "bad", "records": records(bad)})
    assert r.status_code == 422 and r.json()["error"]["issues"][0]["code"] == "missing_column"
    no_target = env["reference"].drop(columns="default_next_month")
    r = client.post(f"{API}/datasets/reference", json={"model_id": registered["model_id"], "name": "nt", "records": records(no_target)})
    assert r.status_code == 422


def test_reference_with_missing_values_rejected(client, registered, env):
    ref = env["reference"].astype({"age": float})
    ref.loc[ref.index[:3], "age"] = None
    r = client.post(f"{API}/datasets/reference", json={"model_id": registered["model_id"], "name": "m", "records": records(ref)})
    assert r.status_code == 422 and "missing" in r.json()["error"]["message"]


def test_numeric_looking_prediction_ids_keep_leading_zeros(client, registered, env):
    batch = make_canonical_frame(400, seed=40)
    batch["prediction_id"] = [f"{i:05d}" for i in range(len(batch))]
    proba = predict_proba_positive(env["model"], batch.drop(columns="prediction_id"))
    client.post(f"{API}/predictions", json={"model_id": registered["model_id"], "predictions": [
        {"prediction_id": pid, "predicted_class": int(p >= 0.5), "predicted_probability": float(p)}
        for pid, p in zip(batch["prediction_id"], proba)]})
    r = client.post(f"{API}/labels", json={"model_id": registered["model_id"], "labels": [
        {"prediction_id": pid, "actual_value": int(y)} for pid, y in zip(batch["prediction_id"], batch["default_next_month"])]})
    assert r.status_code == 201
    body = submit_and_run(client, registered, batch.drop(columns="default_next_month")).json()
    assert body["report"]["performance"]["n_labels"] == 400


def test_request_size_limit(client, registered, env):
    big = make_canonical_frame(10_001, seed=1)
    r = client.post(f"{API}/datasets/production", json={"model_id": registered["model_id"], "name": "big", "records": records(big)})
    assert r.status_code == 422 and "at most" in r.json()["error"]["message"]


def test_empty_records_rejected_by_schema(client, registered):
    r = client.post(f"{API}/datasets/production", json={"model_id": registered["model_id"], "name": "e", "records": []})
    assert r.status_code == 422


# --- monitoring -----------------------------------------------------------------

def test_stable_batch_run_and_report_shape(client, registered):
    batch = make_canonical_frame(1000, seed=30).drop(columns="default_next_month")
    r = submit_and_run(client, registered, batch)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["execution_status"] == "completed"
    rep = body["report"]
    assert rep["data_quality"]["status"] in ("valid", "warning")
    assert rep["statuses"]["data_drift"] == "healthy"
    assert rep["performance"] == {"available": False, "reason": "no ground-truth labels received"}
    assert body["statuses"]["performance"] == "unknown"
    assert rep["monitoring_window"] == "2026-W49"


def test_drifted_batch_creates_persisted_alerts(client, registered):
    batch = make_canonical_frame(1000, seed=31)
    batch["age"] = batch["age"] + 20
    body = submit_and_run(client, registered, batch).json()
    assert body["overall_status"] in ("warning", "critical")
    assert "age" in body["report"]["data_drift"]["drifted_features"]
    alerts = client.get(f"{API}/alerts", params={"model_id": registered["model_id"]}).json()
    run_alerts = [a for a in alerts["items"] if a["monitoring_run_id"] == body["id"]]
    drift_alert = next(a for a in run_alerts if a["alert_type"] == "data_drift")
    assert "age" in drift_alert["affected_features"] and drift_alert["status"] == "open"
    assert drift_alert["evidence"]["age"]["p_value_adjusted"] <= 0.05
    assert drift_alert["suggested_action"]


def test_rejected_batch_reports_quality_failure(client, registered):
    batch = make_canonical_frame(500, seed=32).drop(columns="pay_2")
    body = submit_and_run(client, registered, batch).json()
    assert body["execution_status"] == "completed"
    assert body["report"]["data_quality"]["status"] == "rejected"
    assert body["report"]["data_drift"] is None
    assert body["statuses"]["data_drift"] == "unknown"


def test_run_validates_dataset_roles(client, registered):
    r = client.post(f"{API}/monitoring/run", json={
        "model_id": registered["model_id"], "reference_dataset_id": registered["reference_id"],
        "production_dataset_id": registered["reference_id"]})
    assert r.status_code == 422


def test_history_and_report_retrieval(client, registered):
    hist = client.get(f"{API}/monitoring/results", params={"model_id": registered["model_id"], "limit": 2}).json()
    assert hist["total"] >= 3 and len(hist["items"]) == 2
    assert "report" not in hist["items"][0]
    run_id = hist["items"][0]["id"]
    full = client.get(f"{API}/monitoring/results/{run_id}").json()
    assert full["id"] == run_id and full["report"]["monitoring_run_id"] == run_id
    assert client.get(f"{API}/monitoring/results/does-not-exist").status_code == 404


# --- predictions, labels and performance -------------------------------------------

def test_predictions_labels_and_performance(client, registered, env):
    batch = make_canonical_frame(800, seed=33)
    batch["prediction_id"] = [f"p-{i}" for i in range(len(batch))]
    proba = predict_proba_positive(env["model"], batch.drop(columns="prediction_id"))
    preds = [{"prediction_id": pid, "predicted_class": int(p >= 0.5), "predicted_probability": float(p)}
             for pid, p in zip(batch["prediction_id"], proba)]
    r = client.post(f"{API}/predictions", json={"model_id": registered["model_id"], "predictions": preds})
    assert r.status_code == 201 and r.json()["accepted"] == 800

    labelled = batch.iloc[:600]
    labels = [{"prediction_id": pid, "actual_value": int(y)} for pid, y in zip(labelled["prediction_id"], labelled["default_next_month"])]
    r = client.post(f"{API}/labels", json={"model_id": registered["model_id"], "labels": labels})
    assert r.status_code == 201 and r.json()["accepted"] == 600

    body = submit_and_run(client, registered, batch.drop(columns="default_next_month")).json()
    perf = body["report"]["performance"]
    assert perf["available"] is True and perf["n_labels"] == 600
    expected = classification_metrics(labelled["default_next_month"].to_numpy(), proba[:600])
    assert perf["metrics"]["roc_auc"] == pytest.approx(expected["roc_auc"])
    assert body["statuses"]["performance"] in ("healthy", "warning", "critical")


def test_prediction_and_label_integrity(client, registered):
    mid = registered["model_id"]
    dup = client.post(f"{API}/predictions", json={"model_id": mid, "predictions": [
        {"prediction_id": "p-0", "predicted_class": 0, "predicted_probability": 0.1}]})
    assert dup.status_code == 409
    in_request = client.post(f"{API}/predictions", json={"model_id": mid, "predictions": [
        {"prediction_id": "x", "predicted_class": 0, "predicted_probability": 0.1},
        {"prediction_id": "x", "predicted_class": 0, "predicted_probability": 0.1}]})
    assert in_request.status_code == 422
    bad_prob = client.post(f"{API}/predictions", json={"model_id": mid, "predictions": [
        {"prediction_id": "y", "predicted_class": 0, "predicted_probability": 1.5}]})
    assert bad_prob.status_code == 422
    unknown = client.post(f"{API}/labels", json={"model_id": mid, "labels": [{"prediction_id": "nope", "actual_value": 1}]})
    assert unknown.status_code == 422
    relabel = client.post(f"{API}/labels", json={"model_id": mid, "labels": [{"prediction_id": "p-0", "actual_value": 1}]})
    assert relabel.status_code == 409


# --- alerts -----------------------------------------------------------------------

def test_alert_lifecycle(client, registered):
    items = client.get(f"{API}/alerts", params={"status": "open"}).json()["items"]
    alert_id = items[0]["id"]
    r = client.patch(f"{API}/alerts/{alert_id}", json={"status": "resolved"})
    assert r.status_code == 200 and r.json()["status"] == "resolved" and r.json()["resolved_at"]
    resolved = client.get(f"{API}/alerts", params={"status": "resolved"}).json()["items"]
    assert any(a["id"] == alert_id for a in resolved)
    assert client.patch(f"{API}/alerts/{alert_id}", json={"status": "deleted"}).status_code == 422
    assert client.patch(f"{API}/alerts/missing", json={"status": "open"}).status_code == 404


# --- persistence and auth -------------------------------------------------------------

def test_history_survives_restart(env, client, registered):
    before = client.get(f"{API}/monitoring/results").json()["total"]
    with TestClient(create_app(env["settings"])) as fresh:
        after = fresh.get(f"{API}/monitoring/results").json()
        assert after["total"] == before > 0
        assert fresh.get(f"{API}/models/{registered['model_id']}").status_code == 200


def test_api_key_enforced_when_configured(env, tmp_path):
    settings = ApiSettings(**{**env["settings"].__dict__, "api_key": "s3cret",
                              "database_url": f"sqlite:///{tmp_path / 'auth.sqlite'}"})
    with TestClient(create_app(settings)) as c:
        assert c.get(f"{API}/health").status_code == 200  # health stays open
        assert c.get(f"{API}/models").status_code == 401
        assert c.get(f"{API}/models", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get(f"{API}/models", headers={"X-API-Key": "s3cret"}).status_code == 200


# --- dashboard support: export, performance history, simulation lab -------------------

def test_report_export(client, registered):
    run_id = client.get(f"{API}/monitoring/results").json()["items"][0]["id"]
    md = client.get(f"{API}/monitoring/results/{run_id}/export")
    assert md.status_code == 200 and md.headers["content-type"].startswith("text/markdown")
    assert md.text.startswith(f"# DriftWatch monitoring report {run_id}") and "## Feature drift" in md.text
    assert "attachment" in md.headers["content-disposition"]
    js = client.get(f"{API}/monitoring/results/{run_id}/export", params={"format": "json"})
    assert js.json()["id"] == run_id


def test_performance_history(client, registered):
    series = client.get(f"{API}/monitoring/performance", params={"model_id": registered["model_id"]}).json()
    assert {p["metric"] for p in series} >= {"roc_auc", "f1", "recall"}
    assert all(p["sample_count"] >= 200 for p in series)
    assert client.get(f"{API}/monitoring/performance", params={"model_id": 999}).status_code == 404


def test_scenario_catalogue(client):
    ids = {s["scenario_id"] for s in client.get(f"{API}/simulations/scenarios").json()}
    assert {"no_drift", "limit_bal_increase", "downturn_concept"} <= ids


def test_simulation_lab_run_is_marked_simulated(client, registered):
    r = client.post(f"{API}/simulations", json={
        "model_id": registered["model_id"], "reference_dataset_id": registered["reference_id"],
        "scenario_id": "age_increase", "magnitude": 0.3, "n": 800, "seed": 1, "with_labels": True})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["report"]["simulated"] is True
    assert "age" in body["report"]["data_drift"]["drifted_features"]
    assert body["report"]["performance"]["available"] is True
    ds = client.get(f"{API}/datasets/{body['production_dataset_id']}").json()
    assert ds["simulated"] is True and ds["source"] == "simulation:age_increase"


def test_simulation_rejects_unknown_scenario(client, registered):
    r = client.post(f"{API}/simulations", json={
        "model_id": registered["model_id"], "reference_dataset_id": registered["reference_id"],
        "scenario_id": "meteor", "magnitude": 1})
    assert r.status_code == 422
