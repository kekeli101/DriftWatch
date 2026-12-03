"""Phase 2: split the data, establish the reference dataset, train and save models.

Steps:
    1. Load the processed dataset and verify it against its provenance record.
    2. Stratified 60/20/20 split into train, test and production_holdout.
    3. Save the partitions. The training partition becomes the versioned
       reference dataset and is never modified afterwards.
    4. For each algorithm: 5-fold CV on train, fit on train, evaluate once on
       test, and save a versioned artifact.

The production_holdout partition is not scored here. It is reserved for the
drift-simulation experiments in Phase 4.

Usage:
    python scripts/train_model.py [--version 1.0.0] [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from driftwatch import config
from driftwatch.ingestion.loader import (
    DatasetIntegrityError,
    load_processed,
    sha256_file,
    write_processed,
)
from driftwatch.ingestion.schema import CREDIT_DEFAULT_SCHEMA, FeatureRole
from driftwatch.modeling.artifacts import artifact_dir, save_model_artifact
from driftwatch.modeling.evaluation import classification_metrics
from driftwatch.modeling.preprocessing import model_feature_groups
from driftwatch.modeling.split import check_disjoint, stratified_split
from driftwatch.modeling.train import (
    MODEL_ALGORITHMS,
    build_model_pipeline,
    cross_validate_pipeline,
    estimator_params,
    predict_proba_positive,
)

REFERENCE_VERSION = "v1"
PRIMARY_ALGORITHM = "logistic_regression"


def partition_paths() -> dict[str, Path]:
    return {
        "train": config.REFERENCE_DATA_DIR / f"credit_default_reference_{REFERENCE_VERSION}.csv",
        "test": config.PROCESSED_DATA_DIR / "splits" / f"test_{REFERENCE_VERSION}.csv",
        "production_holdout": config.PROCESSED_DATA_DIR
        / "splits"
        / f"production_holdout_{REFERENCE_VERSION}.csv",
    }


def load_verified_dataset() -> tuple[pd.DataFrame, str]:
    processed = config.PROCESSED_DATA_DIR / config.PROCESSED_DATASET_FILENAME
    metadata_path = config.PROCESSED_DATA_DIR / config.PROCESSED_METADATA_FILENAME
    if not processed.exists():
        raise FileNotFoundError(f"{processed} missing; run scripts/download_data.py first")
    expected = json.loads(metadata_path.read_text())["processed_sha256"]
    actual = sha256_file(processed)
    if actual != expected:
        raise DatasetIntegrityError(f"{processed} does not match its metadata checksum")
    return load_processed(processed), actual


def save_partitions(partitions: dict[str, pd.DataFrame], source_sha: str) -> dict:
    """Write partitions; refuse to change an existing reference dataset."""
    paths = partition_paths()
    target = CREDIT_DEFAULT_SCHEMA.target
    records = {}
    for name, part in partitions.items():
        path = paths[name]
        if path.exists():
            existing = load_processed(path)
            # Compare values only: a reloaded CSV has a fresh RangeIndex.
            if not existing.equals(part.reset_index(drop=True)):
                raise DatasetIntegrityError(
                    f"{path} exists with different contents. Reference data is "
                    "immutable: bump REFERENCE_VERSION instead of overwriting."
                )
        else:
            write_processed(part, path)
        records[name] = {
            "path": str(path.relative_to(config.DATA_DIR)),
            "sha256": sha256_file(path),
            "rows": int(len(part)),
            "positive_rate": round(float(part[target].mean()), 6),
        }
    meta = {
        "reference_version": REFERENCE_VERSION,
        "reference_partition": "train",
        "source_processed_sha256": source_sha,
        "schema": {"name": CREDIT_DEFAULT_SCHEMA.name, "version": CREDIT_DEFAULT_SCHEMA.version},
        "split": {
            "method": "stratified on target",
            "fractions": config.SPLIT_FRACTIONS,
            "seed": config.RANDOM_SEED,
        },
        "partitions": records,
    }
    meta_path = config.REFERENCE_DATA_DIR / f"credit_default_reference_{REFERENCE_VERSION}.metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default="1.0.0", help="model version to write")
    parser.add_argument("--force", action="store_true", help="overwrite existing artifacts of this version")
    args = parser.parse_args()

    schema = CREDIT_DEFAULT_SCHEMA
    target = schema.target
    id_col = schema.names_by_role(FeatureRole.IDENTIFIER)[0]

    df, source_sha = load_verified_dataset()
    partitions = stratified_split(df, target, config.SPLIT_FRACTIONS, config.RANDOM_SEED)
    check_disjoint(partitions, id_col)
    assert sum(len(p) for p in partitions.values()) == len(df)
    split_meta = save_partitions(partitions, source_sha)
    for name, rec in split_meta["partitions"].items():
        print(f"{name:<19} {rec['rows']:>6} rows  default rate {rec['positive_rate']:.4f}")

    train, test = partitions["train"], partitions["test"]
    X_train, y_train = train, train[target]
    X_test, y_test = test, test[target]

    report = {"created_at": datetime.now(UTC).isoformat(timespec="seconds"), "models": {}}
    for algorithm in MODEL_ALGORITHMS:
        print(f"\n== {algorithm} ==")
        pipeline = build_model_pipeline(
            algorithm, schema, config.MODEL_EXCLUDED_FEATURES, config.CATEGORY_MERGES, config.RANDOM_SEED
        )
        cv = cross_validate_pipeline(pipeline, X_train, y_train, config.RANDOM_SEED)
        pipeline.fit(X_train, y_train)
        test_metrics = classification_metrics(
            y_test.to_numpy(), predict_proba_positive(pipeline, X_test), config.DECISION_THRESHOLD
        )

        name = f"credit_default_{algorithm}"
        metadata = {
            "model_name": name,
            "model_version": args.version,
            "algorithm": algorithm,
            "role": "baseline" if algorithm == PRIMARY_ALGORITHM else "comparison",
            "created_at": report["created_at"],
            "schema": split_meta["schema"],
            "reference_dataset": {
                "version": REFERENCE_VERSION,
                "sha256": split_meta["partitions"]["train"]["sha256"],
            },
            "input_columns": schema.column_names,
            "model_features": model_feature_groups(schema, config.MODEL_EXCLUDED_FEATURES),
            "excluded_features": list(config.MODEL_EXCLUDED_FEATURES),
            "category_merges": {k: {str(a): b for a, b in v.items()} for k, v in config.CATEGORY_MERGES.items()},
            "encoded_feature_names": list(pipeline.named_steps["preprocess"].get_feature_names_out()),
            "hyperparameters": estimator_params(pipeline),
            "decision_threshold": config.DECISION_THRESHOLD,
            "seed": config.RANDOM_SEED,
            "metrics": {"cv_train_5fold": cv, "test": test_metrics},
        }
        out_dir = save_model_artifact(
            pipeline, metadata, artifact_dir(config.MODELS_DIR, name, args.version), overwrite=args.force
        )
        report["models"][name] = {"artifact_dir": str(out_dir), **metadata["metrics"]}

        print("  5-fold CV on train (mean ± sd):")
        for metric, s in cv.items():
            print(f"    {metric:<10} {s['mean']:.4f} ± {s['std']:.4f}")
        print("  test set:")
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"):
            print(f"    {metric:<10} {test_metrics[metric]:.4f}")
        print(f"    confusion  {test_metrics['confusion_matrix']}")
        print(f"  saved to {out_dir}")

    report_path = config.MODELS_DIR / f"training_report_{args.version}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nReport: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
