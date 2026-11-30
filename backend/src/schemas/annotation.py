"""Request and response shapes for the partial-video annotation ledger."""
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.domain.algorithm import CHANNELS


_FIELD_NAMES = tuple(CHANNELS)


class LedgerCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    capacity_minutes: int = Field(ge=0, le=2500)


class PartialObservationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    observation_ref: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    squad: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    readings: dict[str, float] = Field(min_length=1)

    def constrained(self, approved_fields):
        unknown = set(self.readings) - set(_FIELD_NAMES)
        if unknown:
            raise ValueError(f"Unknown measurement fields: {sorted(unknown)}.")
        not_approved = set(self.readings) - set(approved_fields)
        if not_approved:
            raise ValueError(f"Only approved fields are accepted: {sorted(not_approved)} not approved.")
        if not any(field in self.readings for field in approved_fields):
            raise ValueError("At least one approved field must be present.")
        return self


class ClaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    claim_key: str = Field(min_length=1, max_length=96)


class ConsumptionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actual_minutes: int = Field(ge=0)
    value: float = Field(allow_inf_nan=False)


class BadClipInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    observation_ref: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    field_name: str | None = Field(default=None)
    note: str = Field(min_length=4, max_length=600)


class TaskItem(BaseModel):
    id: UUID
    observation_ref: str
    field_name: str
    duration_minutes: int
    state: str
    actual_minutes: int | None
    updated_at: datetime


class PatternItem(BaseModel):
    missing_pattern: list[str]
    holdout_squads: list[str]
    balanced_accuracy: float
    adopted: bool


class LedgerDetail(BaseModel):
    id: UUID
    run_id: UUID
    dataset_id: UUID
    capacity_minutes: int
    reserved_minutes: int
    settled_minutes: int
    remaining_minutes: int
    approved_fields: list[str]
    pattern_report: dict[str, Any]
    created_at: datetime


class PlanItem(BaseModel):
    observation_ref: str
    missing_fields: list[str]
    cost_minutes: int
    pattern_adopted: bool
    pattern_balanced_accuracy: float | None
    projected_label: str | None
    task_ids: list[str]


class PlanDetail(BaseModel):
    capacity_minutes: int
    reserved_minutes: int
    settled_minutes: int
    remaining_minutes: int
    items: list[PlanItem]
    deferred: list[dict[str, Any]]
    signable_handoffs_worst_case: int


class SigningItem(BaseModel):
    id: UUID
    observation_ref: str
    predicted_label: str
    readings: dict[str, Any]
    basis: dict[str, Any]
    signed_by: str
    created_at: datetime
