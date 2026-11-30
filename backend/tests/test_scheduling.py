"""Re-planning maximises worst-case signable handoffs within remaining time.

The knapsack and task-state machine are tested independently of the robust
envelope: ``completion_verdict`` is pinned to a signable result except in the
one test that exercises the real verdict. The envelope itself is covered in
test_corner_property and test_imputation.
"""
import pytest

from src.domain import scheduling
from src.domain.algorithm import LABELS


def _ledger(approved, patterns, capacity=100, reserved=0, settled=0):
    return {
        "capacity_minutes": capacity, "reserved_minutes": reserved, "settled_minutes": settled,
        "approved_fields": list(approved), "scaling": {f: {"min": 0.0, "scale": 1.0} for f in approved},
        "train_points": [(0.0, 0.0)], "train_labels": [LABELS[0]],
        "pattern_report": {"threshold": 0.78, "patterns": patterns},
    }


def _pattern(mask, accuracy):
    return {"missing_pattern": list(mask), "balanced_accuracy": accuracy}


def _task(task_id, observation_id, field, minutes, state):
    return {
        "id": task_id, "observation_id": observation_id, "field_name": field,
        "duration_minutes": minutes, "state": state,
    }


@pytest.fixture(autouse=True)
def _signable_completion(monkeypatch):
    monkeypatch.setattr(
        scheduling, "completion_verdict",
        lambda ledger, observation: {
            "status": "signable", "predicted_label": LABELS[0],
            "missing_fields": [], "evaluations_checked": 1, "evidence": []},
    )


def test_knapsack_maximises_signable_handoffs_under_remaining_minutes():
    approved = ("lead_sync_ms", "light_index")
    ledger = _ledger(
        approved,
        [_pattern(("light_index",), 0.9), _pattern(("lead_sync_ms",), 0.9),
         _pattern(approved, 0.85)],
        capacity=100, reserved=40, settled=10,  # remaining = 50
    )
    observations = [
        {"id": "o1", "observation_ref": "obs-001", "readings": {"lead_sync_ms": 4.0}},
        {"id": "o2", "observation_ref": "obs-002", "readings": {"lead_sync_ms": 8.0}},
        {"id": "o3", "observation_ref": "obs-003", "readings": {}},
    ]
    tasks = [
        _task("t1", "o1", "light_index", 10, "pending"),
        _task("t2", "o2", "light_index", 10, "pending"),
        _task("t3", "o3", "lead_sync_ms", 30, "pending"),
        _task("t4", "o3", "light_index", 20, "pending"),
    ]
    plan = scheduling.re_plan(ledger, observations, tasks, 0.78)
    assert plan["remaining_minutes"] == 50
    refs = [item["observation_ref"] for item in plan["items"]]
    assert refs == ["obs-001", "obs-002"]  # two cheap bundles beat one expensive
    assert plan["signable_handoffs_worst_case"] == 2
    deferred = {item["observation_ref"]: item["reason"] for item in plan["deferred"]}
    assert deferred["obs-003"] == "insufficient_remaining_minutes"


def test_pattern_below_line_is_never_scheduled():
    approved = ("lead_sync_ms", "light_index")
    ledger = _ledger(approved, [_pattern(("light_index",), 0.50)], capacity=100)
    observations = [{"id": "o1", "observation_ref": "obs-100", "readings": {"lead_sync_ms": 1.0}}]
    tasks = [_task("t1", "o1", "light_index", 5, "pending")]
    plan = scheduling.re_plan(ledger, observations, tasks, 0.78)
    assert plan["items"] == []
    assert plan["signable_handoffs_worst_case"] == 0
    assert plan["deferred"][0]["reason"] == "pattern_below_threshold"


def test_unanimous_envelope_gate_blocks_otherwise_affordable_bundle(monkeypatch):
    approved = ("lead_sync_ms", "light_index")
    ledger = _ledger(approved, [_pattern(("light_index",), 0.9)], capacity=100)
    # Override the autouse signable stub with a pending envelope.
    monkeypatch.setattr(
        scheduling, "completion_verdict",
        lambda ledger, observation: {
            "status": "pending", "predicted_label": None,
            "missing_fields": ["light_index"], "candidate_labels": list(LABELS), "evidence": []},
    )
    observations = [{"id": "o1", "observation_ref": "obs-100", "readings": {"lead_sync_ms": 1.0}}]
    tasks = [_task("t1", "o1", "light_index", 5, "pending")]
    plan = scheduling.re_plan(ledger, observations, tasks, 0.78)
    assert plan["items"] == []
    assert plan["deferred"][0]["reason"] == "worst_case_not_unanimous"


def test_open_task_states_include_bad_pending_but_exclude_finished():
    approved = ("lead_sync_ms", "light_index")
    ledger = _ledger(approved, [_pattern(("light_index",), 0.95),
                                _pattern(("lead_sync_ms",), 0.95)], capacity=100)
    observations = [
        {"id": "o1", "observation_ref": "obs-a", "readings": {"lead_sync_ms": 2.0}},
        {"id": "o2", "observation_ref": "obs-b", "readings": {"light_index": 50.0}},
        {"id": "o3", "observation_ref": "obs-c", "readings": {}},
    ]
    tasks = [
        _task("t1", "o1", "light_index", 5, "bad_pending"),   # still open
        _task("t2", "o2", "lead_sync_ms", 5, "claimed"),      # not an open planning state
        _task("t3", "o3", "lead_sync_ms", 5, "void"),         # withdrawn
        _task("t4", "o3", "light_index", 5, "completed"),     # settled
    ]
    plan = scheduling.re_plan(ledger, observations, tasks, 0.78)
    refs = {item["observation_ref"] for item in plan["items"]}
    assert refs == {"obs-a"}
    deferred_refs = {item["observation_ref"] for item in plan["deferred"]}
    assert "obs-b" not in deferred_refs and "obs-c" not in deferred_refs


def test_plan_is_deterministic_with_lexicographic_tie_break():
    approved = ("lead_sync_ms", "light_index")
    ledger = _ledger(approved, [_pattern(("light_index",), 0.9)], capacity=10)
    observations = [
        {"id": "o2", "observation_ref": "obs-z", "readings": {"lead_sync_ms": 2.0}},
        {"id": "o1", "observation_ref": "obs-a", "readings": {"lead_sync_ms": 3.0}},
    ]
    tasks = [
        _task("t1", "o2", "light_index", 8, "pending"),
        _task("t2", "o1", "light_index", 8, "pending"),
    ]
    first = scheduling.re_plan(ledger, observations, tasks, 0.78)
    second = scheduling.re_plan(ledger, list(reversed(observations)), list(reversed(tasks)), 0.78)
    assert first == second
    assert [item["observation_ref"] for item in first["items"]] == ["obs-a"]


def test_completion_verdict_when_all_approved_fields_present(monkeypatch):
    # Use the real verdict for the fully annotated baseline (no missing field).
    monkeypatch.undo()
    approved = ("lead_sync_ms", "light_index")
    points = [(0.0, 0.5)] * 6
    labels = [LABELS[0]] * 6
    ledger = {
        **_ledger(approved, []),
        "train_points": points, "train_labels": labels,
        "scaling": {f: {"min": 0.0, "scale": 1.0} for f in approved},
    }
    observation = {"id": "o1", "observation_ref": "obs-1",
                   "readings": {"lead_sync_ms": 0.1, "light_index": 0.5}}
    verdict = scheduling.completion_verdict(ledger, observation)
    assert verdict["status"] == "signable"
    assert verdict["predicted_label"] in LABELS
    assert verdict["missing_fields"] == []
