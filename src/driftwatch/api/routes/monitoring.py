from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from driftwatch.api.deps import get_cache, get_session, get_settings
from driftwatch.api.schemas import MonitoringReport, MonitoringRunList, MonitoringRunRequest, MonitoringRunSummary
from driftwatch.config import ApiSettings
from driftwatch.database import repository as repo
from driftwatch.services import monitoring as svc

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


def _report(run) -> MonitoringReport:
    return MonitoringReport(**MonitoringRunSummary.from_run(run).model_dump(), report=run.report)


@router.post("/run", response_model=MonitoringReport, status_code=status.HTTP_201_CREATED)
def run_monitoring(body: MonitoringRunRequest, s: Session = Depends(get_session),
                   settings: ApiSettings = Depends(get_settings), cache: svc.MonitorCache = Depends(get_cache)):
    """Run monitoring for a production batch against a reference dataset (synchronous)."""
    run = svc.run_monitoring(s, settings, cache, body.model_id, body.reference_dataset_id,
                             body.production_dataset_id, body.monitoring_window)
    return _report(run)


@router.get("/results", response_model=MonitoringRunList)
def list_results(model_id: int | None = None, limit: int = Query(default=50, ge=1, le=500),
                 offset: int = Query(default=0, ge=0), s: Session = Depends(get_session)):
    """Monitoring history, newest first (summaries without the full report)."""
    rows, total = repo.list_runs(s, model_id, limit, offset)
    return MonitoringRunList(total=total, items=[MonitoringRunSummary.from_run(r) for r in rows])


@router.get("/results/{run_id}", response_model=MonitoringReport)
def get_result(run_id: str, s: Session = Depends(get_session)):
    """Full monitoring report with all statistical evidence."""
    return _report(svc.get_run_or_404(s, run_id))
