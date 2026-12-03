from typing import Literal

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from driftwatch.api.deps import get_session, get_settings
from driftwatch.api.schemas import DatasetCreate, DatasetOut
from driftwatch.config import ApiSettings
from driftwatch.database import repository as repo
from driftwatch.services import registry

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _create(kind: str, body: DatasetCreate, s: Session, settings: ApiSettings) -> DatasetOut:
    ds = registry.register_dataset(s, settings, body.model_id, kind, body.name, body.records, body.source, body.metadata)
    return DatasetOut.from_dataset(ds)


@router.post("/reference", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
def register_reference(body: DatasetCreate, s: Session = Depends(get_session), settings: ApiSettings = Depends(get_settings)):
    """Register a reference dataset. It must pass validation and include the target."""
    return _create("reference", body, s, settings)


@router.post("/production", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
def submit_production(body: DatasetCreate, s: Session = Depends(get_session), settings: ApiSettings = Depends(get_settings)):
    """Submit a production batch. It is validated when a monitoring run uses it.

    Include a `prediction_id` column to link rows to recorded predictions and labels.
    """
    return _create("production", body, s, settings)


@router.get("", response_model=list[DatasetOut])
def list_datasets(model_id: int | None = None, dataset_type: Literal["reference", "production"] | None = Query(default=None),
                  s: Session = Depends(get_session)):
    return [DatasetOut.from_dataset(d) for d in repo.list_datasets(s, model_id, dataset_type)]


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int, s: Session = Depends(get_session)):
    return DatasetOut.from_dataset(registry.get_dataset_or_404(s, dataset_id))
