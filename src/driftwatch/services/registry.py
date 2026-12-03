"""Model and dataset registration.

Security: model artifacts are joblib pickles, and loading one can execute
code. Registration therefore accepts only a path *inside* the configured
models directory, and every load verifies the artifact's checksum against its
metadata. Submitted datasets are stored as CSV under the storage directory;
nothing submitted is ever executed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from driftwatch.config import ApiSettings, QualityThresholds
from driftwatch.database import repository as repo
from driftwatch.database.models import Dataset, RegisteredModel
from driftwatch.ingestion.loader import DatasetIntegrityError, sha256_file
from driftwatch.ingestion.schema import SCHEMAS, DatasetSchema
from driftwatch.modeling.artifacts import load_model_artifact
from driftwatch.monitoring.quality import validate_batch
from driftwatch.services.errors import ConflictError, InvalidRequestError, NotFoundError


def resolve_artifact_dir(settings: ApiSettings, artifact_location: str) -> Path:
    """Resolve a location relative to the models directory, refusing escapes."""
    base = settings.models_dir.resolve()
    candidate = (base / artifact_location).resolve()
    if not candidate.is_relative_to(base):
        raise InvalidRequestError("artifact_location must be inside the models directory")
    if not candidate.is_dir():
        raise InvalidRequestError(f"no model artifact at {artifact_location!r}")
    return candidate


def schema_for(model: RegisteredModel) -> DatasetSchema:
    return DatasetSchema.from_dict(model.schema_definition)


def register_model(s: Session, settings: ApiSettings, artifact_location: str) -> RegisteredModel:
    directory = resolve_artifact_dir(settings, artifact_location)
    try:
        _, meta = load_model_artifact(directory)
    except (FileNotFoundError, KeyError) as exc:
        raise InvalidRequestError(f"artifact is incomplete: {exc}") from exc
    except DatasetIntegrityError as exc:
        raise InvalidRequestError(str(exc)) from exc
    schema_name = meta.get("schema", {}).get("name")
    schema = SCHEMAS.get(schema_name)
    if schema is None:
        raise InvalidRequestError(f"artifact declares unknown schema {schema_name!r}")
    if repo.find_model(s, meta["model_name"], meta["model_version"]):
        raise ConflictError(f"model {meta['model_name']} {meta['model_version']} is already registered")
    return repo.add(s, RegisteredModel(
        name=meta["model_name"], version=meta["model_version"], algorithm=meta["algorithm"],
        artifact_location=str(directory.relative_to(settings.models_dir.resolve())),
        schema_version=schema.version, schema_definition=schema.to_dict(), model_metadata=meta,
    ))


def get_model_or_404(s: Session, model_id: int) -> RegisteredModel:
    model = repo.get_model(s, model_id)
    if model is None:
        raise NotFoundError(f"model {model_id} not found")
    return model


def _store_frame(settings: ApiSettings, df: pd.DataFrame) -> tuple[Path, str]:
    content = df.to_csv(index=False, lineterminator="\n").encode()
    digest = hashlib.sha256(content).hexdigest()
    directory = settings.storage_dir / "datasets"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{digest}.csv"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(content)
        tmp.replace(path)
    return path, digest


def register_dataset(
    s: Session,
    settings: ApiSettings,
    model_id: int,
    dataset_type: str,
    name: str,
    records: list[dict[str, Any]],
    source: str = "api",
    metadata: dict[str, Any] | None = None,
) -> Dataset:
    """Store a dataset for a model.

    Reference datasets must pass validation (a broken baseline would make every
    later comparison misleading) and must contain the target, which the
    concept-drift indicators need. Production batches are stored as received;
    their validation is part of each monitoring run, so a rejected batch still
    gets a full report.
    """
    model = get_model_or_404(s, model_id)
    if not records:
        raise InvalidRequestError("records must not be empty")
    if len(records) > settings.max_rows_per_request:
        raise InvalidRequestError(f"at most {settings.max_rows_per_request} records per request")
    df = pd.DataFrame.from_records(records)
    schema = schema_for(model)
    if dataset_type == "reference":
        check = validate_batch(df, schema, QualityThresholds())
        if check.rejected:
            raise InvalidRequestError({"message": "reference dataset failed validation",
                                       "issues": [i.to_dict() for i in check.issues if i.severity.value == "error"]})
        if schema.target not in df.columns:
            raise InvalidRequestError(f"reference dataset must include the target column {schema.target!r}")
        incomplete = [c for c in schema.column_names if c in df.columns and df[c].isna().any()]
        if incomplete:
            raise InvalidRequestError(f"reference dataset must not contain missing values; found in {incomplete}")
    path, digest = _store_frame(settings, df)
    return repo.add(s, Dataset(
        name=name, dataset_type=dataset_type, model_id=model.id, schema_version=model.schema_version,
        source=source, storage_path=str(path.relative_to(settings.storage_dir)), sha256=digest,
        row_count=len(df), dataset_metadata=metadata or {},
    ))


def get_dataset_or_404(s: Session, dataset_id: int) -> Dataset:
    ds = repo.get_dataset(s, dataset_id)
    if ds is None:
        raise NotFoundError(f"dataset {dataset_id} not found")
    return ds


def load_dataset_frame(settings: ApiSettings, dataset: Dataset) -> pd.DataFrame:
    path = settings.storage_dir / dataset.storage_path
    if not path.exists():
        raise NotFoundError(f"stored file for dataset {dataset.id} is missing")
    if sha256_file(path) != dataset.sha256:
        raise DatasetIntegrityError(f"stored file for dataset {dataset.id} failed its checksum")
    # Identifiers stay text: "007" must not become 7 and miss its label.
    return pd.read_csv(path, dtype={"prediction_id": str})
