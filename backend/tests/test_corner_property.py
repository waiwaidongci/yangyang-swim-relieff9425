"""Property check: the conservative interval envelope never hides a label.

Exact L1 distance intervals bound each neighbour over the whole legal filling
box. The envelope is sound (a superset of every label a brute-force grid
reaches) rather than necessarily tight, so it can only cause extra pending
verdicts, never a wrong unanimous signing.
"""
import itertools
import random

from src.domain import imputation


def _problem(seed, n_train=24):
    rng = random.Random(seed)
    approved = ("lead_sync_ms", "light_index", "approach_speed_mps")
    train_points = [(rng.random(), rng.random(), rng.random()) for _ in range(n_train)]
    train_labels = [rng.choice(list(imputation.LABELS)) for _ in train_points]
    scaling = {
        "lead_sync_ms": {"min": -300.0, "scale": 600.0},
        "light_index": {"min": 0.0, "scale": 100.0},
        "approach_speed_mps": {"min": 0.0, "scale": 5.0},
    }
    return approved, scaling, train_points, train_labels, rng


def _grid_labels(readings, missing, approved, scaling, train_points, train_labels, steps=7):
    """Ground truth: every label seen while sweeping the interior grid."""
    missing_indexes = [i for i, f in enumerate(approved) if f in missing]
    grid = [v / steps for v in range(steps + 1)]
    labels = set()
    for coords in itertools.product(grid, repeat=len(missing_indexes)):
        point = []
        for index, field in enumerate(approved):
            if field in readings:
                point.append(imputation.scale_value(field, readings[field], scaling))
            else:
                point.append(coords[missing_indexes.index(index)])
        label, _ = imputation.classify(point, train_points, train_labels)
        labels.add(label)
    return labels


def test_interval_labels_never_hide_a_grid_reachable_label_two_missing():
    # Soundness: the conservative envelope must be a superset of every label
    # the brute-force grid actually reaches (it may additionally stay pending).
    for seed in range(120):
        approved, scaling, points, labels, rng = _problem(seed, n_train=10 + seed % 25)
        missing = ("lead_sync_ms", "light_index")
        readings = {"approach_speed_mps": rng.uniform(0.0, 5.0)}
        interval_labels, _intervals = imputation.worst_case_labels(
            readings, missing, approved, scaling, points, labels)
        grid_labels = _grid_labels(readings, missing, approved, scaling, points, labels)
        assert grid_labels <= interval_labels, (
            f"seed {seed}: hidden label grid={sorted(grid_labels)} "
            f"interval={sorted(interval_labels)}")


def test_interval_labels_never_hide_a_grid_reachable_label_three_missing():
    for seed in range(60):
        approved, scaling, points, labels, _rng = _problem(seed, n_train=12 + seed % 20)
        interval_labels, _intervals = imputation.worst_case_labels(
            {}, approved, approved, scaling, points, labels)
        grid_labels = _grid_labels({}, approved, approved, scaling, points, labels, steps=5)
        assert grid_labels <= interval_labels, f"seed {seed}"


def test_interval_envelope_is_sound_for_single_missing_field():
    for seed in range(80):
        approved, scaling, points, labels, rng = _problem(seed, n_train=10 + seed % 25)
        missing = ("light_index",)
        readings = {
            "lead_sync_ms": rng.uniform(-300.0, 300.0),
            "approach_speed_mps": rng.uniform(0.0, 5.0),
        }
        interval_labels, _intervals = imputation.worst_case_labels(
            readings, missing, approved, scaling, points, labels)
        grid_labels = _grid_labels(readings, missing, approved, scaling, points, labels, steps=9)
        assert grid_labels <= interval_labels, f"seed {seed}"


def test_unanimous_grid_verdict_is_signed_not_held_pending():
    # Three well-separated clusters on the present coordinate.
    approved = ("lead_sync_ms", "light_index")
    points = [
        (0.0, 0.0), (0.01, 0.99), (0.02, 0.5),          # early cluster near x=0
        (0.5, 0.0), (0.51, 0.99), (0.49, 0.5),          # on_time cluster near x=0.5
        (0.98, 0.0), (0.99, 0.99), (1.0, 0.5),          # late cluster near x=1
    ]
    labels = ["early"] * 3 + ["on_time"] * 3 + ["late"] * 3
    scaling = {"lead_sync_ms": {"min": -300.0, "scale": 600.0},
               "light_index": {"min": 0.0, "scale": 100.0}}

    # A missing field swept over its WIDE original range keeps every class
    # feasible, so the conservative envelope correctly refuses to sign.
    wide = imputation.robust_verdict(
        {"lead_sync_ms": -295.0}, ("light_index",), approved, scaling, points, labels)
    assert wide["status"] == "pending"
    assert set(wide["candidate_labels"]) == set(labels)

    # Dropping the discriminating coordinate is pending as well.
    dropped = imputation.robust_verdict(
        {"light_index": 50.0}, ("lead_sync_ms",), approved, scaling, points, labels)
    assert dropped["status"] == "pending"
    assert set(dropped["candidate_labels"]) == set(labels)

    # When the missing field's legal box is narrow, tightly packed same-class
    # neighbours dominate the five slots and the verdict can sign. Build dense
    # clusters so a competing class cannot keep two feasible neighbours.
    dense_points, dense_labels = [], []
    for class_index, class_label in enumerate(imputation.LABELS):
        centre_x = class_index / 2.0
        for replica in range(6):
            dense_points.append((centre_x + 0.001 * replica, 0.5 + 0.001 * (replica % 2)))
            dense_labels.append(class_label)
    original = imputation.FIELD_RANGES["light_index"]
    imputation.FIELD_RANGES["light_index"] = (48.0, 52.0)
    try:
        narrow = imputation.robust_verdict(
            {"lead_sync_ms": -295.0}, ("light_index",), approved, scaling,
            dense_points, dense_labels)
    finally:
        imputation.FIELD_RANGES["light_index"] = original
    assert narrow["status"] == "signable" and narrow["predicted_label"] == "early"

    # Fully present inside the early cluster signs early without any sweep.
    full = imputation.robust_verdict(
        {"light_index": 50.0, "lead_sync_ms": -295.0}, (), approved, scaling, points, labels)
    assert full["status"] == "signable" and full["predicted_label"] == "early"
