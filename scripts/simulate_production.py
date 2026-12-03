"""Drive a running DriftWatch API with simulated production traffic.

For each window it:
  1. draws a batch from the production holdout using a drift scenario;
  2. scores it with the model and records the predictions (POST /predictions);
  3. submits the batch, linked through a prediction_id column
     (POST /datasets/production; marked as simulated);
  4. optionally records delayed labels for the window (POST /labels);
  5. runs monitoring (POST /monitoring/run) and prints the outcome.

The model and reference dataset v1 are registered first if they are missing.

Usage (with the API running, e.g. `uvicorn driftwatch.api.main:app`):
    python scripts/simulate_production.py --scenario limit_bal_increase --magnitude 0.1 --windows 3
    python scripts/simulate_production.py --scenario downturn_concept --magnitude 0.2 --labels
Set DRIFTWATCH_API_KEY if the API requires a key.
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid

import httpx
import numpy as np
import pandas as pd

from driftwatch import config
from driftwatch.ingestion.loader import load_processed
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA
from driftwatch.modeling.artifacts import artifact_dir, load_model_artifact
from driftwatch.modeling.train import predict_proba_positive
from driftwatch.simulation.drift_generator import DriftGenerator
from driftwatch.simulation.scenarios import SCENARIOS

ARTIFACT = "versions/credit_default_logistic_regression-1.0.0"


def to_records(df: pd.DataFrame) -> list[dict]:
    return [{k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
            for row in df.to_dict(orient="records")]


def check(resp: httpx.Response) -> dict:
    if resp.status_code >= 400:
        sys.exit(f"{resp.request.method} {resp.request.url} → {resp.status_code}: {resp.text[:500]}")
    return resp.json()


def ensure_model_and_reference(client: httpx.Client) -> tuple[int, int]:
    models = check(client.get("/models"))
    model = next((m for m in models if m["artifact_location"] == ARTIFACT), None)
    if model is None:
        model = check(client.post("/models", json={"artifact_location": ARTIFACT}))
        print(f"Registered model {model['name']} {model['version']} (id {model['id']})")
    refs = check(client.get("/datasets", params={"model_id": model["id"], "dataset_type": "reference"}))
    if refs:
        return model["id"], refs[0]["id"]
    reference = load_processed(config.REFERENCE_DATA_DIR / "credit_default_reference_v1.csv")
    ref = check(client.post("/datasets/reference", json={
        "model_id": model["id"], "name": "credit_default_reference_v1",
        "records": to_records(reference), "source": "scripts/train_model.py"}, timeout=120))
    print(f"Registered reference dataset v1 (id {ref['id']}, {ref['row_count']} rows)")
    return model["id"], ref["id"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=os.environ.get("DRIFTWATCH_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="no_drift")
    parser.add_argument("--magnitude", type=float, default=None, help="defaults to the scenario's strongest level")
    parser.add_argument("--windows", type=int, default=1)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--labels", action="store_true", help="also submit delayed ground-truth labels")
    args = parser.parse_args()

    headers = {"X-API-Key": os.environ["DRIFTWATCH_API_KEY"]} if os.environ.get("DRIFTWATCH_API_KEY") else {}
    scenario = SCENARIOS[args.scenario]
    magnitude = scenario.magnitudes[-1] if args.magnitude is None else args.magnitude

    model, _ = load_model_artifact(artifact_dir(config.MODELS_DIR, "credit_default_logistic_regression", "1.0.0"))
    holdout = load_processed(config.PROCESSED_DATA_DIR / "splits" / "production_holdout_v1.csv")
    gen = DriftGenerator(holdout, CREDIT_DEFAULT_SCHEMA, "v1", score_fn=lambda df: predict_proba_positive(model, df))
    target = CREDIT_DEFAULT_SCHEMA.target

    with httpx.Client(base_url=f"{args.url}/api/v1", headers=headers, timeout=60) as client:
        model_id, reference_id = ensure_model_and_reference(client)
        for w in range(args.windows):
            batch = scenario.build(gen, args.n, args.seed + w, magnitude)
            df = batch.data.copy()
            run_tag = uuid.uuid4().hex[:8]
            df["prediction_id"] = [f"{run_tag}-{i}" for i in range(len(df))]

            labels = df.pop(target)
            scoreable = df.drop(columns="prediction_id")
            if not batch.metadata["scenario"].startswith("quality_"):
                proba = predict_proba_positive(model, scoreable.assign(**{target: 0}))
                check(client.post("/predictions", json={"model_id": model_id, "predictions": [
                    {"prediction_id": pid, "predicted_class": int(p >= 0.5), "predicted_probability": float(p)}
                    for pid, p in zip(df["prediction_id"], proba)]}))
                if args.labels:
                    check(client.post("/labels", json={"model_id": model_id, "labels": [
                        {"prediction_id": pid, "actual_value": int(y)} for pid, y in zip(df["prediction_id"], labels)]}))

            meta = {k: v for k, v in batch.metadata.items()}
            prod = check(client.post("/datasets/production", json={
                "model_id": model_id, "name": f"{args.scenario} window {w}", "records": to_records(df),
                "source": f"simulation:{args.scenario}", "metadata": meta}))
            run = check(client.post("/monitoring/run", json={
                "model_id": model_id, "reference_dataset_id": reference_id,
                "production_dataset_id": prod["id"], "monitoring_window": f"sim-{run_tag}-w{w}"}))

            rep = run["report"]
            drifted = (rep.get("data_drift") or {}).get("drifted_features", [])
            print(f"\nwindow {w}: scenario={args.scenario} magnitude={magnitude} run={run['id']}")
            print(f"  overall: {run['overall_status']}   statuses: {run['statuses']}")
            print(f"  drifted features: {drifted or 'none'}")
            for a in rep["alerts"]:
                print(f"  [{a['severity'].upper()}] {a['category']}: {a['description'][:150]}")
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    sys.exit(main())
