"""HTTP surface for the robust partial-video annotation ledger."""
from uuid import UUID

from fastapi import APIRouter, Depends

from src.cache import write_allowed
from src.enums import Role
from src.security import require
from src.schemas.annotation import (
    BadClipInput,
    ClaimInput,
    ConsumptionInput,
    LedgerCreate,
    LedgerDetail,
    PartialObservationInput,
    PlanDetail,
    SigningItem,
    TaskItem,
)
from src.services import annotation


router = APIRouter(prefix="/runs/{run_id}/annotation", tags=["Partial annotation ledger"])


def _writable(user):
    if not write_allowed(f"annotation:{user['id']}", 30):
        from src.errors import Problem
        raise Problem(429, "annotation_limited", "Annotation quota reached.")


@router.post("/ledger", response_model=LedgerDetail, status_code=201)
def open_ledger(run_id: UUID, data: LedgerCreate, user=Depends(require(Role.ANALYST))):
    _writable(user)
    return annotation.create_ledger(run_id, data, user["id"])


@router.get("/ledger", response_model=LedgerDetail)
def read_ledger(run_id: UUID, _user=Depends(require(Role.ANALYST))):
    return annotation.get_ledger(run_id)


@router.post("/partials", status_code=201)
def record_partial(run_id: UUID, data: PartialObservationInput,
                   user=Depends(require(Role.ANALYST))):
    _writable(user)
    return annotation.add_partial(run_id, data, user["id"])


@router.get("/tasks", response_model=list[TaskItem])
def tasks(run_id: UUID, _user=Depends(require(Role.ANALYST))):
    return annotation.list_tasks(run_id)


@router.post("/tasks/{task_id}/claims", status_code=201)
def claim(run_id: UUID, task_id: UUID, data: ClaimInput,
          user=Depends(require(Role.ANALYST))):
    _writable(user)
    return annotation.claim_task(run_id, task_id, data, user["id"])


@router.post("/tasks/{task_id}/consumption")
def consume(run_id: UUID, task_id: UUID, data: ConsumptionInput,
            user=Depends(require(Role.ANALYST))):
    _writable(user)
    return annotation.report_consumption(run_id, task_id, data, user["id"])


@router.post("/bad-clips", status_code=201)
def bad_clip(run_id: UUID, data: BadClipInput, user=Depends(require(Role.ANALYST))):
    _writable(user)
    return annotation.register_bad_clip(run_id, data, user["id"])


@router.get("/bad-clips")
def list_bad(run_id: UUID, _user=Depends(require(Role.ANALYST))):
    return annotation.list_bad_clips(run_id)


@router.get("/plan", response_model=PlanDetail)
def plan(run_id: UUID, _user=Depends(require(Role.ANALYST))):
    return annotation.plan(run_id)


@router.post("/signings/{observation_ref}", status_code=201)
def sign(run_id: UUID, observation_ref: str, user=Depends(require(Role.REVIEWER))):
    return annotation.sign(run_id, observation_ref, user["id"])


@router.get("/signings", response_model=list[SigningItem])
def signings(run_id: UUID, _user=Depends(require(Role.REVIEWER))):
    return annotation.list_signings(run_id)


@router.get("/events")
def events(run_id: UUID, _user=Depends(require(Role.REVIEWER))):
    return annotation.list_events(run_id)
