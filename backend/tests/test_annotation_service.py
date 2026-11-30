"""Service workflow against an in-memory fake (no PostgreSQL required).

The fake connection implements only the storage primitives the annotation
service calls, letting us verify ordering, idempotency and minute accounting.
"""
from contextlib import contextmanager

import pytest
from psycopg.types.json import Jsonb

from src.domain.algorithm import LABELS
from src.schemas.annotation import BadClipInput, ClaimInput, ConsumptionInput, LedgerCreate, PartialObservationInput
from src.services import annotation as service


def _decode(value):
    """Mimic psycopg returning decoded Python values instead of Jsonb wrappers."""
    if isinstance(value, Jsonb):
        return value.obj
    if isinstance(value, dict):
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_decode(item) for item in value]
    return value


ANALYST = "11111111-1111-1111-1111-111111111111"
REVIEWER = "22222222-2222-2222-2222-222222222222"
APPROVED = ("lead_sync_ms", "light_index")


def _dataset_rows():
    rows = []
    for squad in range(8):
        for phase, label in enumerate(LABELS):
            for replica in range(3):
                rows.append({
                    "id": f"r-{squad}-{phase}-{replica}", "squad": f"S{squad}",
                    "lead_sync_ms": 5.0 * phase + replica, "stance_drift_cm": 1.0,
                    "arm_timing_ms": 2.0, "body_angle_deg": 60.0, "light_index": 50.0,
                    "splash_area": 40.0, "approach_speed_mps": 1.5, "outcome": label,
                })
    return rows


class FakeConn:
    def __init__(self, state):
        self.state = state

    def execute(self, sql, args=()):  # noqa: C901 - small test double
        args = tuple(_decode(arg) for arg in args)
        state = self.state
        if "INSERT INTO annotation_ledgers" in sql:
            ledger = {
                "id": args[0], "run_id": args[1], "dataset_id": args[2],
                "capacity_minutes": args[3], "reserved_minutes": 0, "settled_minutes": 0,
                "approved_fields": args[4], "train_points": args[5], "train_labels": args[6],
                "scaling": args[7], "pattern_report": args[8], "created_by": args[9],
            }
            state["ledgers"].append(ledger)
            return FakeResult(ledger)
        if "SELECT * FROM annotation_ledgers WHERE run_id" in sql:
            match = [row for row in state["ledgers"] if row["run_id"] == args[0]]
            return FakeResult(match[0] if match else None)
        if "INSERT INTO pattern_validations" in sql or "INSERT INTO ledger_events" in sql \
                or "INSERT INTO audit_events" in sql or "INSERT INTO bad_clips" in sql:
            if "bad_clips" in sql:
                clip = {"id": args[0], "ledger_id": args[1], "observation_id": args[2],
                        "field_name": args[3], "note": args[4], "registered_by": args[5]}
                state["bad_clips"].append(clip)
                return FakeResult(clip)
            if "ledger_events" in sql:
                # ledger_events(ledger_id, actor_id, action, target, details)
                state["events"].append({"action": args[2], "target": args[3], "details": args[4]})
                return FakeResult({"id": len(state["events"]), "created_at": "now"})
            state["events"].append((sql, args))
            return FakeResult(None)
        if "INSERT INTO partial_observations" in sql:
            partial = {"id": args[0], "ledger_id": args[1], "observation_ref": args[2],
                       "squad": args[3], "readings": args[4], "created_by": args[5]}
            state["partials"].append(partial)
            return FakeResult(partial)
        if "SELECT * FROM partial_observations WHERE id" in sql:
            match = [row for row in state["partials"] if row["id"] == args[0]]
            return FakeResult(match[0] if match else None)
        if "SELECT * FROM partial_observations WHERE ledger_id" in sql:
            if len(args) == 1:  # list_partials
                return FakeResult([row for row in state["partials"]
                                   if row["ledger_id"] == args[0]])
            match = [row for row in state["partials"]
                     if row["ledger_id"] == args[0] and row["observation_ref"] == args[1]]
            return FakeResult(match[0] if match else None)
        if "UPDATE partial_observations SET readings" in sql:
            for row in state["partials"]:
                if row["id"] == args[1]:
                    row["readings"] = args[0]
                    return FakeResult(row)
        if "INSERT INTO annotation_tasks" in sql:
            task = {"id": args[0], "ledger_id": args[1], "observation_id": args[2],
                    "field_name": args[3], "duration_minutes": args[4], "state": "pending",
                    "actual_minutes": None}
            state["tasks"].append(task)
            return FakeResult(task)
        if "SELECT * FROM annotation_tasks WHERE id" in sql:
            match = [row for row in state["tasks"] if row["id"] == args[0]]
            return FakeResult(match[0] if match else None)
        if "SELECT * FROM annotation_tasks WHERE ledger_id" in sql:
            return FakeResult([row for row in state["tasks"] if row["ledger_id"] == args[0]])
        if "UPDATE annotation_tasks SET state" in sql:
            for row in state["tasks"]:
                if row["id"] == args[2]:
                    row["state"] = args[0]
                    row["actual_minutes"] = args[1] if args[1] is not None else row["actual_minutes"]
                    return FakeResult(row)
        if "INSERT INTO task_claims" in sql:
            if any(row["claim_key"] == args[2] for row in state["claims"]):
                raise FakeUniqueViolation("duplicate key value violates unique constraint")
            claim = {"id": args[0], "task_id": args[1], "claim_key": args[2],
                     "claimed_by": args[3], "reserved_minutes": args[4]}
            state["claims"].append(claim)
            return FakeResult(claim)
        if "SELECT * FROM task_claims WHERE claim_key" in sql:
            match = [row for row in state["claims"] if row["claim_key"] == args[0]]
            return FakeResult(match[0] if match else None)
        if "SELECT * FROM task_claims WHERE task_id" in sql:
            match = [row for row in state["claims"]
                     if row["task_id"] == args[0] and row["claim_key"] == args[1]]
            return FakeResult(match[0] if match else None)
        if "UPDATE annotation_ledgers SET reserved_minutes=reserved_minutes" in sql:
            ledger = next(row for row in state["ledgers"] if row["id"] == args[1])
            ledger["reserved_minutes"] += args[0]
            return FakeResult(ledger)
        if "SET reserved_minutes=reserved_minutes" in sql and "settled_minutes=settled_minutes" in sql:
            ledger = next(row for row in state["ledgers"] if row["id"] == args[2])
            ledger["reserved_minutes"] += args[0]
            ledger["settled_minutes"] += args[1]
            return FakeResult(ledger)
        if "INSERT INTO handoff_signings" in sql:
            if any(row["observation_id"] == args[2] for row in state["signings"]):
                return FakeResult(None)
            signing = {"id": args[0], "ledger_id": args[1], "observation_id": args[2],
                       "predicted_label": args[3], "readings": args[4], "basis": args[5],
                       "signed_by": args[6]}
            state["signings"].append(signing)
            return FakeResult({"id": signing["id"]})
        if "SELECT * FROM handoff_signings WHERE observation_id" in sql:
            match = [row for row in state["signings"] if row["observation_id"] == args[0]]
            return FakeResult(match[0] if match else None)
        if "FROM handoff_signings s" in sql:
            partials = {row["id"]: row for row in state["partials"]}
            joined = []
            for row in state["signings"]:
                if row["ledger_id"] == args[0]:
                    joined.append({
                        **row,
                        "observation_ref": partials[row["observation_id"]]["observation_ref"],
                        "signed_by": "reviewer",
                        "created_at": "2026-11-30T12:00:00Z",
                    })
            return FakeResult(joined)
        if "FROM ledger_events e" in sql:
            return FakeResult([
                {"action": event["action"], "target": event["target"],
                 "details": event["details"], "actor": "analyst",
                 "created_at": "2026-11-30T12:00:00Z"}
                for event in state["events"] if isinstance(event, dict)
            ])
        raise AssertionError(f"Unhandled SQL in fake: {sql[:60]}")


class FakeResult:
    def __init__(self, value):
        self.value = value

    def fetchone(self):
        return self.value

    def fetchall(self):
        return self.value


class FakeUniqueViolation(Exception):
    """Mirrors psycopg's unique-constraint error for the in-memory double."""


class FakePool:
    def __init__(self, state):
        self.state = state

    @contextmanager
    def connection(self):
        yield FakeConn(self.state)


@pytest.fixture
def wired(monkeypatch):
    rows = _dataset_rows()
    state = {"ledgers": [], "partials": [], "tasks": [], "claims": [],
             "bad_clips": [], "signings": [], "events": []}
    monkeypatch.setattr(service.pool, "connection", FakePool(state).connection, raising=False)
    monkeypatch.setattr(service.runs, "retrieve",
                        lambda conn, run_id: {"id": run_id, "dataset_id": "ds-1", "state": "succeeded",
                                              "report": {"diagnostics": {"selected_fields": list(APPROVED)}}})
    monkeypatch.setattr(service.reviews, "retrieve",
                        lambda conn, run_id: {"verdict": "approve", "note": "ok"})
    monkeypatch.setattr(service.datasets, "retrieve",
                        lambda conn, dataset_id: {"id": dataset_id, "rows": rows, "checksum": "a" * 64})
    monkeypatch.setattr(service.audit, "record", lambda *args, **kwargs: None)
    return state


def _open_ledger(wired, capacity=100):
    return service.create_ledger("run-1", LedgerCreate(capacity_minutes=capacity), ANALYST)


def _add_partial(wired, ref="obs-1", readings=None, squad="S9"):
    readings = {"lead_sync_ms": 6.0} if readings is None else readings
    return service.add_partial(
        "run-1", PartialObservationInput(observation_ref=ref, squad=squad, readings=readings), ANALYST,
    )


def test_ledger_opens_with_pattern_report_and_then_partial_makes_tasks(wired):
    ledger = _open_ledger(wired)
    patterns = ledger["pattern_report"]["patterns"]
    # Empty-mask baseline plus every non-empty subset of two fields.
    assert {tuple(p["missing_pattern"]) for p in patterns} == {
        (), ("lead_sync_ms",), ("light_index",), ("lead_sync_ms", "light_index")}
    assert patterns[0]["missing_pattern"] == []
    assert ledger["remaining_minutes"] == 100
    created = _add_partial(wired)
    assert [task["field_name"] for task in created["tasks"]] == ["light_index"]
    assert created["tasks"][0]["duration_minutes"] == 5  # one five-minute block


def test_claim_is_idempotent_and_reserves_minutes_once(wired):
    _open_ledger(wired, capacity=50)
    created = _add_partial(wired)
    task_id = created["tasks"][0]["id"]
    payload = ClaimInput(claim_key="key-7")
    first = service.claim_task("run-1", task_id, payload, ANALYST)
    second = service.claim_task("run-1", task_id, payload, ANALYST)
    assert first["idempotent_replay"] is False and second["idempotent_replay"] is True
    assert first["claim_id"] == second["claim_id"]
    ledger = service.get_ledger("run-1")
    assert ledger["reserved_minutes"] == 5  # not doubled on retry
    assert ledger["remaining_minutes"] == 45


def test_claim_rejected_when_budget_cannot_cover_task(wired):
    _open_ledger(wired, capacity=4)
    created = _add_partial(wired)
    with pytest.raises(service.Problem) as exc:
        service.claim_task("run-1", created["tasks"][0]["id"], ClaimInput(claim_key="k"), ANALYST)
    assert exc.value.code == "budget_exhausted"


def test_claim_key_is_globally_unique_across_tasks(wired):
    _open_ledger(wired, capacity=50)
    first = _add_partial(wired, ref="obs-a")
    second = _add_partial(wired, ref="obs-b")
    service.claim_task("run-1", first["tasks"][0]["id"], ClaimInput(claim_key="shared"), ANALYST)
    with pytest.raises(service.Problem) as exc:
        service.claim_task("run-1", second["tasks"][0]["id"], ClaimInput(claim_key="shared"), ANALYST)
    assert exc.value.code == "claim_key_reused"
    ledger = service.get_ledger("run-1")
    assert ledger["reserved_minutes"] == 5  # still only the first reservation


def test_bad_clip_withdraws_unclaimed_task_without_touching_minutes(wired):
    _open_ledger(wired, capacity=50)
    created = _add_partial(wired)
    task_id = created["tasks"][0]["id"]
    result = service.register_bad_clip(
        "run-1", BadClipInput(observation_ref="obs-1", note="late corrupted clip"), ANALYST)
    effect = result["effects"][0]
    assert effect["effect"] == "withdrawn" and effect["minutes_returned"] == 0
    ledger = service.get_ledger("run-1")
    assert ledger["reserved_minutes"] == 0 and ledger["settled_minutes"] == 0
    # A withdrawn task can no longer be claimed.
    with pytest.raises(service.Problem) as exc:
        service.claim_task("run-1", task_id, ClaimInput(claim_key="k"), ANALYST)
    assert exc.value.code == "task_not_claimable"


def test_bad_clip_on_claimed_task_keeps_reservation_until_actual_usage(wired):
    _open_ledger(wired, capacity=50)
    created = _add_partial(wired)
    task_id = created["tasks"][0]["id"]
    service.claim_task("run-1", task_id, ClaimInput(claim_key="k1"), ANALYST)
    result = service.register_bad_clip(
        "run-1", BadClipInput(observation_ref="obs-1", note="late bad tape"), ANALYST)
    assert result["effects"][0]["effect"] == "awaiting_actual_usage"
    ledger = service.get_ledger("run-1")
    assert ledger["reserved_minutes"] == 5  # reservation survives
    # Actual usage (4 of 5 reserved minutes) then settles the ledger.
    settled = service.report_consumption(
        "run-1", task_id, ConsumptionInput(actual_minutes=4, value=70.0), ANALYST)
    assert settled["state"] == "completed"
    ledger = service.get_ledger("run-1")
    assert ledger["reserved_minutes"] == 0 and ledger["settled_minutes"] == 4
    assert ledger["remaining_minutes"] == 46


def test_consumption_over_limit_or_range_is_rejected(wired):
    _open_ledger(wired)
    created = _add_partial(wired)
    task_id = created["tasks"][0]["id"]
    service.claim_task("run-1", task_id, ClaimInput(claim_key="k1"), ANALYST)
    with pytest.raises(service.Problem) as exc:
        service.report_consumption(
            "run-1", task_id, ConsumptionInput(actual_minutes=9, value=50.0), ANALYST)
    assert exc.value.code == "consumption_over_limit"
    with pytest.raises(service.Problem) as exc:
        service.report_consumption(
            "run-1", task_id, ConsumptionInput(actual_minutes=3, value=500.0), ANALYST)
    assert exc.value.code == "reading_out_of_range"


def test_replan_reflects_settled_minutes_and_adopted_patterns(wired, monkeypatch):
    from src.domain import scheduling
    # Pin the envelope to signable so this test isolates budget/knapsack logic.
    monkeypatch.setattr(
        scheduling, "completion_verdict",
        lambda ledger, observation: {
            "status": "signable", "predicted_label": "early",
            "missing_fields": ["light_index"], "evaluations_checked": 1, "evidence": []},
    )
    _open_ledger(wired, capacity=30)
    # Mark the single-missing-field pattern as adopted so the scheduling
    # knapsack is exercised independently of the holdout metric itself.
    ledger_row = wired["ledgers"][0]
    for pattern in ledger_row["pattern_report"]["patterns"]:
        if pattern["missing_pattern"] == ["light_index"]:
            pattern["adopted"] = True
            pattern["balanced_accuracy"] = 0.9
    _add_partial(wired, ref="obs-a", readings={"lead_sync_ms": 6.0})
    _add_partial(wired, ref="obs-b", readings={"lead_sync_ms": 7.0})
    plan = service.plan("run-1")
    # Each completion costs 5 minutes; both fit in 30 for an adopted pattern.
    refs = {item["observation_ref"] for item in plan["items"]}
    assert refs == {"obs-a", "obs-b"}
    assert plan["signable_handoffs_worst_case"] == 2
    assert plan["remaining_minutes"] == 30


def test_sign_freezes_immutable_snapshot_and_blocks_resigning(wired):
    _open_ledger(wired)
    _add_partial(wired, ref="obs-1", readings={"lead_sync_ms": 6.0, "light_index": 55.0})
    signing = service.sign("run-1", "obs-1", REVIEWER)
    assert signing["predicted_label"] in LABELS
    assert signing["basis"]["evaluations_checked"] == 1
    assert len(signing["basis"]["neighbors"]) == 5
    with pytest.raises(service.Problem) as exc:
        service.sign("run-1", "obs-1", REVIEWER)
    assert exc.value.code == "verdict_finalized"
    stored = wired["signings"][0]
    assert stored["readings"] == {"lead_sync_ms": 6.0, "light_index": 55.0}


def test_sign_refused_when_fillings_disagree(wired):
    _open_ledger(wired)
    # Only light_index present; lead_sync_ms missing and fully range-swept.
    _add_partial(wired, ref="obs-9", readings={"light_index": 50.0})
    with pytest.raises(service.Problem) as exc:
        service.sign("run-1", "obs-9", REVIEWER)
    assert exc.value.code in {"verdict_pending", "pattern_not_adopted"}


def test_partial_rejects_non_approved_and_out_of_range_readings(wired):
    _open_ledger(wired)
    with pytest.raises(service.Problem) as exc:
        _add_partial(wired, ref="x1", readings={"splash_area": 10.0})
    assert exc.value.code == "invalid_partial"
    with pytest.raises(service.Problem) as exc:
        _add_partial(wired, ref="x2", readings={"lead_sync_ms": 999.0})
    assert exc.value.code == "reading_out_of_range"
