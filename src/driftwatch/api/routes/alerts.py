from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from driftwatch.api.deps import get_session
from driftwatch.api.schemas import AlertList, AlertOut, AlertUpdate
from driftwatch.database import repository as repo
from driftwatch.services import monitoring as svc

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("", response_model=AlertList)
def list_alerts(model_id: int | None = None,
                status: Literal["open", "acknowledged", "resolved"] | None = None,
                severity: Literal["warning", "critical"] | None = None,
                limit: int = Query(default=50, ge=1, le=500), offset: int = Query(default=0, ge=0),
                s: Session = Depends(get_session)):
    rows, total = repo.list_alerts(s, model_id, status, severity, limit, offset)
    return AlertList(total=total, items=[AlertOut.model_validate(a) for a in rows])


@router.patch("/{alert_id}", response_model=AlertOut)
def update_alert(alert_id: str, body: AlertUpdate, s: Session = Depends(get_session)):
    """Acknowledge or resolve an alert (or reopen it)."""
    return AlertOut.model_validate(svc.update_alert_status(s, alert_id, body.status))
