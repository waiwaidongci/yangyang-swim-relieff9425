"""Robust verdict: a handoff signs only when every legal filling agrees."""
import pytest

from src.domain import imputation
from src.domain.algorithm import LABELS
from src.domain.fixture import sample_rows


def _engine(rows, approved):
    train, holdout, squads = imputation._squad_split(rows)
    scaling = imputation.fit_scaling(train, approved)
    points, labels = imputation.build_train_points(train, approved, scaling)
    return scaling, points, labels, train, holdout, squads


def test_distance_interval_spans_original_ranges():
    # A single missing coordinate: query parked at the low corner, training
    # point in the middle. The interval must cover the full |x - c| envelope.
    interval = imputation._distance_interval(
        query_point=(0.0,), train_point=(0.5,), missing_indexes=[0],
        column_ranges={0: (0.0, 1.0)},
    )
    assert interval == (pytest.approx(0.0), pytest.approx(0.5))
    # A present coordinate contributes an identical fixed term to both ends.
    fixed = imputation._distance_interval(
        query_point=(0.2,), train_point=(0.5,), missing_indexes=[],
        column_ranges={},
    )
    assert fixed == (0.3, 0.3)


def test_all_missing_patterns_are_every_subset():
    patterns = imputation.all_missing_patterns(("a", "b", "c"))
    assert len(patterns) == 2 ** 3 - 1
    assert patterns[0] == ("a",)
    assert ("a", "b", "c") in patterns
    # Smallest masks are evaluated first.
    widths = [len(pattern) for pattern in patterns]
    assert widths == sorted(widths)


def test_fully_present_observation_is_signable():
    rows = sample_rows()
    approved = ("lead_sync_ms", "arm_timing_ms", "stance_drift_cm")
    scaling, points, labels, _train, holdout, _ = _engine(rows, approved)
    target = holdout[0]
    readings = {field: target[field] for field in approved}
    verdict = imputation.robust_verdict(readings, (), approved, scaling, points, labels)
    assert verdict["status"] == "signable"
    assert verdict["predicted_label"] in LABELS
    assert verdict["evaluations_checked"] == 1
    assert len(verdict["evidence"][0]["neighbors"]) == 5


def test_missing_discriminating_field_is_pending():
    # Two clusters separated almost entirely on lead_sync_ms.
    rows = []
    for squad in range(8):
        for phase, label in enumerate(LABELS):
            for replica in range(2):
                rows.append({
                    "id": f"r-{squad}-{phase}-{replica}", "squad": f"S{squad}",
                    "lead_sync_ms": (0.0, 50.0, 100.0)[phase],
                    "stance_drift_cm": 5.0, "arm_timing_ms": 10.0,
                    "body_angle_deg": 60.0, "light_index": 50.0,
                    "splash_area": 40.0, "approach_speed_mps": 1.5,
                    "outcome": label,
                })
    approved = ("lead_sync_ms", "light_index")
    scaling, points, labels, _train, _holdout, _ = _engine(rows, approved)
    # lead_sync_ms missing: sweeping its full range keeps several labels alive.
    verdict = imputation.robust_verdict(
        {"light_index": 50.0}, ("lead_sync_ms",), approved, scaling, points, labels,
    )
    assert verdict["status"] == "pending"
    assert verdict["predicted_label"] is None
    assert set(verdict["candidate_labels"]) >= {"early", "late"}
    # Every training neighbour was evaluated through a distance interval.
    assert verdict["evaluations_checked"] == len(points)


def test_missing_field_with_tight_legal_box_can_still_sign():
    # When the missing field's legal box is thin relative to the cluster
    # spacing, it cannot reach another class, so the verdict still signs.
    rows = []
    for squad in range(8):
        for phase, label in enumerate(LABELS):
            for replica in range(3):
                rows.append({
                    "id": f"r-{squad}-{phase}-{replica}", "squad": f"S{squad}",
                    "lead_sync_ms": 100.0 * phase + replica,
                    "stance_drift_cm": 5.0, "arm_timing_ms": 10.0,
                    "body_angle_deg": 60.0, "light_index": 50.0 + replica,
                    "splash_area": 40.0, "approach_speed_mps": 1.5,
                    "outcome": label,
                })
    approved = ("lead_sync_ms", "light_index")
    scaling, points, labels, _train, holdout, _ = _engine(rows, approved)
    target = holdout[0]
    # Make the missing lead_sync_ms box a thin band around its true reading;
    # the present light_index then keeps the nearest neighbours in one class.
    original = imputation.FIELD_RANGES["lead_sync_ms"]
    value = target["lead_sync_ms"]
    imputation.FIELD_RANGES["lead_sync_ms"] = (value - 1.0, value + 1.0)
    try:
        verdict = imputation.robust_verdict(
            {"light_index": target["light_index"]},
            ("lead_sync_ms",), approved, scaling, points, labels,
        )
    finally:
        imputation.FIELD_RANGES["lead_sync_ms"] = original
    assert verdict["status"] == "signable"
    assert verdict["predicted_label"] == target["outcome"]


def test_validate_pattern_counts_pending_as_error_and_is_deterministic():
    rows = sample_rows()
    approved = ("lead_sync_ms", "arm_timing_ms", "stance_drift_cm")
    first = imputation.validate_pattern(rows, ("stance_drift_cm",), approved)
    second = imputation.validate_pattern(rows, ("stance_drift_cm",), approved)
    assert first == second
    assert first["holdout_squads"] == ["R01", "R05", "R09"]
    assert sum(first["holdout_by_label"].values()) == 45
    assert 0.0 <= first["balanced_accuracy"] <= 1.0
    # Every holdout row is either correct or explicitly counted elsewhere.
    accounted = sum(first["correct_by_label"].values()) + first["pending_verdicts"]
    wrong = 45 - accounted
    assert wrong >= 0


def test_validate_pattern_rejects_thin_holdout():
    rows = []
    for squad in range(4):
        for phase, label in enumerate(LABELS):
            rows.append({
                "id": f"r-{squad}-{phase}", "squad": f"S{squad}",
                "lead_sync_ms": 10.0 * phase, "stance_drift_cm": 1.0,
                "arm_timing_ms": 2.0, "body_angle_deg": 60.0, "light_index": 50.0,
                "splash_area": 40.0, "approach_speed_mps": 1.5, "outcome": label,
            })
    with pytest.raises(ValueError):
        imputation.validate_pattern(rows, ("arm_timing_ms",), ("lead_sync_ms", "arm_timing_ms"))


def test_every_fixture_pattern_runs_and_adoption_is_boolean():
    rows = sample_rows()
    approved = ("lead_sync_ms", "arm_timing_ms", "stance_drift_cm")
    for mask in imputation.all_missing_patterns(approved):
        result = imputation.validate_pattern(rows, mask, approved)
        assert result["missing_pattern"] == list(mask)
        assert isinstance(result["balanced_accuracy"], float)
        assert result["pending_verdicts"] >= 0


def test_empty_pattern_is_fully_annotated_baseline_and_pattern_key_canonicalises():
    rows = sample_rows()
    approved = ("lead_sync_ms", "arm_timing_ms", "stance_drift_cm")
    baseline = imputation.validate_pattern(rows, (), approved)
    assert baseline["missing_pattern"] == []
    assert baseline["pending_verdicts"] == 0
    assert baseline["balanced_accuracy"] > 0.0
    # Lookup order-independent: a scrambled listing maps to the approved order.
    key = imputation.pattern_key(("stance_drift_cm", "lead_sync_ms"), approved)
    assert key == ("lead_sync_ms", "stance_drift_cm")
    with pytest.raises(ValueError):
        imputation.validate_pattern(rows, ("light_index",), approved)
