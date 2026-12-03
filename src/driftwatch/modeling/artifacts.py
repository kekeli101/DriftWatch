"""Saving and loading versioned model artifacts.

An artifact is a directory ``<models_dir>/versions/<name>-<version>/`` that
holds:

* ``model.joblib``: the fitted pipeline (preprocessing and classifier);
* ``metadata.json``: provenance, decisions, metrics, and the model file's
  SHA-256.

Loading checks that checksum before unpickling. joblib files are pickles and
can run code when loaded, so only load artifacts this project produced.
"""

from __future__ import annotations

import json
import platform
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.pipeline import Pipeline

from driftwatch.ingestion.loader import DatasetIntegrityError, sha256_file

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"


def artifact_dir(models_dir: Path, name: str, version: str) -> Path:
    return Path(models_dir) / "versions" / f"{name}-{version}"


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "joblib": joblib.__version__,
    }


def save_model_artifact(
    pipeline: Pipeline, metadata: dict[str, Any], directory: Path, overwrite: bool = False
) -> Path:
    """Write the pipeline and its metadata. Refuses to overwrite by default."""
    directory = Path(directory)
    model_path = directory / MODEL_FILENAME
    if model_path.exists() and not overwrite:
        raise FileExistsError(
            f"{directory} already holds a model; bump the version or pass overwrite=True"
        )
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    record = {
        **metadata,
        "artifact": {"file": MODEL_FILENAME, "sha256": sha256_file(model_path)},
        "library_versions": library_versions(),
    }
    (directory / METADATA_FILENAME).write_text(json.dumps(record, indent=2) + "\n")
    return directory


def load_model_artifact(directory: Path) -> tuple[Pipeline, dict[str, Any]]:
    """Load a pipeline after verifying its checksum against the metadata."""
    directory = Path(directory)
    metadata = json.loads((directory / METADATA_FILENAME).read_text())
    model_path = directory / metadata["artifact"]["file"]
    actual = sha256_file(model_path)
    if actual != metadata["artifact"]["sha256"]:
        raise DatasetIntegrityError(
            f"model checksum mismatch in {directory}: "
            f"expected {metadata['artifact']['sha256']}, got {actual}"
        )
    saved_sklearn = metadata.get("library_versions", {}).get("scikit-learn")
    if saved_sklearn and saved_sklearn != sklearn.__version__:
        warnings.warn(
            f"model saved with scikit-learn {saved_sklearn}, loading with "
            f"{sklearn.__version__}; predictions may differ",
            stacklevel=2,
        )
    return joblib.load(model_path), metadata
