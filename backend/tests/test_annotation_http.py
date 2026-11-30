"""End-to-end HTTP workflow with database/redis dependencies overridden."""
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.enums import Role
from src.routes import annotation as annotation_route
from src.security import current_user
from src.services import annotation as service


# The real lifespan opens Postgres/Redis; tests replace it with a no-op while
# keeping the route table and middleware intact.
@asynccontextmanager
async def _silent_lifespan(_app):
    yield


app.router.lifespan_context = _silent_lifespan

ANALYST = {"id": "11111111-1111-1111-1111-111111111111", "username": "analyst", "role": Role.ANALYST}
REVIEWER = {"id": "22222222-2222-2222-2222-222222222222", "username": "reviewer", "role": Role.REVIEWER}
READER = {"id": "33333333-3333-3333-3333-333333333333", "username": "reader", "role": Role.READER}


@pytest.fixture
def client(monkeypatch):
    # Neutralise the redis write quota for the in-process client.
    monkeypatch.setattr(annotation_route, "write_allowed", lambda *args, **kwargs: True)

    holder = {"user": ANALYST}
    # Overriding current_user keeps the real require() role enforcement live,
    # so swapping the holder flips the authenticated account and exercises 403s.
    app.dependency_overrides[current_user] = lambda: holder["user"]

    from tests import test_annotation_service as harness

    rows = harness._dataset_rows()
    state = {"ledgers": [], "partials": [], "tasks": [], "claims": [],
             "bad_clips": [], "signings": [], "events": []}
    monkeypatch.setattr(service.pool, "connection", harness.FakePool(state).connection, raising=False)
    monkeypatch.setattr(service.runs, "retrieve",
                        lambda conn, run_id: {"id": run_id,
                                              "dataset_id": "44444444-4444-4444-4444-444444444444",
                                              "state": "succeeded",
                                              "report": {"diagnostics": {
                                                  "selected_fields": list(harness.APPROVED)}}})
    monkeypatch.setattr(service.reviews, "retrieve",
                        lambda conn, run_id: {"verdict": "approve", "note": "ok"})
    monkeypatch.setattr(service.datasets, "retrieve",
                        lambda conn, dataset_id: {"id": dataset_id, "rows": rows, "checksum": "b" * 64})
    monkeypatch.setattr(service.audit, "record", lambda *args, **kwargs: None)
    # Ledger inserts return a created_at the response model expects.
    original_execute = harness.FakeConn.execute

    def execute_with_timestamp(self, sql, args=()):
        result = original_execute(self, sql, args)
        value = result.fetchone()
        if isinstance(value, dict) and "created_at" not in value and "capacity_minutes" in value:
            value["created_at"] = "2026-11-30T12:00:00Z"
        return harness.FakeResult(value)

    monkeypatch.setattr(harness.FakeConn, "execute", execute_with_timestamp)
    with TestClient(app) as test_client:
        yield test_client, state, holder
    app.dependency_overrides.clear()


def test_full_annotation_lifecycle_over_http(client):
    http, state, holder = client
    run_id = "77777777-7777-7777-7777-777777777777"
    base = f"/api/runs/{run_id}/annotation"

    # 1. Analyst opens the ledger.
    response = http.post(f"{base}/ledger", json={"capacity_minutes": 120})
    assert response.status_code == 201, response.text
    ledger = response.json()
    assert ledger["remaining_minutes"] == 120
    assert ledger["approved_fields"] == ["lead_sync_ms", "light_index"]

    # 2. A reader is forbidden from writing partials (real role enforcement).
    holder["user"] = READER
    forbidden = http.post(
        f"{base}/partials",
        json={"observation_ref": "x", "squad": "S9", "readings": {"lead_sync_ms": 1.0}},
    )
    assert forbidden.status_code == 403 and forbidden.json()["code"] == "forbidden"
    holder["user"] = ANALYST

    # 3. Record a partial observation; one missing approved field makes a task.
    response = http.post(
        f"{base}/partials",
        json={"observation_ref": "obs-1", "squad": "S9", "readings": {"lead_sync_ms": 6.0}},
    )
    assert response.status_code == 201, response.text
    task = response.json()["tasks"][0]
    assert task["field_name"] == "light_index" and task["duration_minutes"] == 5

    # 4. Claim with an idempotency key, then replay it.
    claim_url = f"{base}/tasks/{task['id']}/claims"
    first = http.post(claim_url, json={"claim_key": "http-key-1"})
    second = http.post(claim_url, json={"claim_key": "http-key-1"})
    assert first.status_code == 201 and second.status_code == 201
    assert second.json()["idempotent_replay"] is True
    assert http.get(f"{base}/ledger").json()["reserved_minutes"] == 5

    # 5. A late bad clip on the claimed task keeps the reservation.
    bad = http.post(f"{base}/bad-clips",
                    json={"observation_ref": "obs-1", "note": "tape arrived corrupt"})
    assert bad.status_code == 201
    assert bad.json()["effects"][0]["effect"] == "awaiting_actual_usage"

    # 6. Real usage settles the ledger and fills the reading.
    consumed = http.post(
        f"{base}/tasks/{task['id']}/consumption",
        json={"actual_minutes": 4, "value": 72.5},
    )
    assert consumed.status_code == 200, consumed.text
    ledger = http.get(f"{base}/ledger").json()
    assert ledger["reserved_minutes"] == 0 and ledger["settled_minutes"] == 4

    # 7. Re-plan reflects the remaining budget.
    plan = http.get(f"{base}/plan")
    assert plan.status_code == 200
    assert plan.json()["remaining_minutes"] == 116

    # 8. An analyst cannot sign; the reviewer signs and freezes the snapshot.
    assert http.post(f"{base}/signings/obs-1").status_code == 403
    holder["user"] = REVIEWER
    signed = http.post(f"{base}/signings/obs-1")
    assert signed.status_code == 201, signed.text
    body = signed.json()
    assert body["readings"] == {"lead_sync_ms": 6.0, "light_index": 72.5}
    assert body["basis"]["dataset_sha256"] == "b" * 64
    assert len(body["basis"]["neighbors"]) == 5
    again = http.post(f"{base}/signings/obs-1")
    assert again.status_code == 409 and again.json()["code"] == "verdict_finalized"
    listed = http.get(f"{base}/signings")
    assert listed.status_code == 200 and len(listed.json()) == 1

    # 9. The event log preserves the confirmation order for re-reading.
    events = http.get(f"{base}/events")
    assert events.status_code == 200
    actions = [row["action"] for row in events.json()]
    assert actions.index("task.claimed") < actions.index("bad_clip.registered")
    assert actions.index("bad_clip.registered") < actions.index("task.consumed")
    assert actions[-1] == "handoff.signed"


def test_validation_errors_are_structured(client):
    http, _state, holder = client
    run_id = "88888888-8888-8888-8888-888888888888"
    base = f"/api/runs/{run_id}/annotation"
    http.post(f"{base}/ledger", json={"capacity_minutes": 60})
    # Non-approved field is rejected at the service boundary with a Problem body.
    response = http.post(
        f"{base}/partials",
        json={"observation_ref": "bad-1", "squad": "S9", "readings": {"splash_area": 10.0}},
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_partial"
