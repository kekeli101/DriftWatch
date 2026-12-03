from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from driftwatch.api.deps import get_session, get_settings
from driftwatch.api.schemas import ModelCreate, ModelDetail, ModelOut
from driftwatch.config import ApiSettings
from driftwatch.database import repository as repo
from driftwatch.services import registry

router = APIRouter(prefix="/models", tags=["models"])


@router.post("", response_model=ModelDetail, status_code=status.HTTP_201_CREATED)
def register_model(body: ModelCreate, s: Session = Depends(get_session), settings: ApiSettings = Depends(get_settings)):
    """Register a trained artifact from the models directory (checksum-verified)."""
    m = registry.register_model(s, settings, body.artifact_location)
    return ModelDetail(**ModelOut.from_model(m).model_dump(), schema_definition=m.schema_definition)


@router.get("", response_model=list[ModelOut])
def list_models(s: Session = Depends(get_session)):
    return [ModelOut.from_model(m) for m in repo.list_models(s)]


@router.get("/{model_id}", response_model=ModelDetail)
def get_model(model_id: int, s: Session = Depends(get_session)):
    m = registry.get_model_or_404(s, model_id)
    return ModelDetail(**ModelOut.from_model(m).model_dump(), schema_definition=m.schema_definition)
