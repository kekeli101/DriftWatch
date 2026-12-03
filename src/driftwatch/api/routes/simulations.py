from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from driftwatch.api.deps import get_cache, get_session, get_settings
from driftwatch.api.routes.monitoring import _report
from driftwatch.api.schemas import MonitoringReport, ScenarioOut, SimulationRequest
from driftwatch.config import ApiSettings
from driftwatch.services import simulation as sim
from driftwatch.services.monitoring import MonitorCache

router = APIRouter(prefix="/simulations", tags=["simulation laboratory"])


@router.get("/scenarios", response_model=list[ScenarioOut])
def scenarios():
    """Drift scenarios the simulation laboratory can generate."""
    return sim.list_scenarios()


@router.post("", response_model=MonitoringReport, status_code=status.HTTP_201_CREATED)
def run_simulation(body: SimulationRequest, s: Session = Depends(get_session),
                   settings: ApiSettings = Depends(get_settings), cache: MonitorCache = Depends(get_cache)):
    """Generate a simulated batch from the production holdout and monitor it.

    The batch is stored as a production dataset flagged `simulated`, with its
    full simulation metadata, so it is never confused with real traffic.
    """
    run = sim.run_simulation(s, settings, cache, body.model_id, body.reference_dataset_id, body.scenario_id,
                             body.magnitude, body.n, body.seed, body.with_labels)
    return _report(run)
