from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from driftwatch.api.deps import get_session, get_settings
from driftwatch.api.schemas import IngestResponse, LabelBatch, PredictionBatch
from driftwatch.config import ApiSettings
from driftwatch.services import monitoring as svc

router = APIRouter(tags=["predictions and labels"])


@router.post("/predictions", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
def submit_predictions(body: PredictionBatch, s: Session = Depends(get_session), settings: ApiSettings = Depends(get_settings)):
    """Record served predictions. prediction_id must be unique per model; the batch is all-or-nothing."""
    n = svc.add_predictions(s, settings, body.model_id, [p.model_dump() for p in body.predictions])
    return IngestResponse(model_id=body.model_id, accepted=n)


@router.post("/labels", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
def submit_labels(body: LabelBatch, s: Session = Depends(get_session), settings: ApiSettings = Depends(get_settings)):
    """Record actual outcomes for previously recorded predictions (all-or-nothing)."""
    n = svc.add_labels(s, settings, body.model_id, [label.model_dump() for label in body.labels])
    return IngestResponse(model_id=body.model_id, accepted=n)
