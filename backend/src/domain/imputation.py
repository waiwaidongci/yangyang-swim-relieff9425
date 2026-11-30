"""Robust five-neighbour classification for partially annotated relay videos.

Only the fields approved by the ReliefF run may carry a verdict. A partial
observation is signable when *every* legal filling of its missing approved
fields, within the original measurement ranges, produces the same five
nearest-neighbour label. Any disagreement leaves the verdict pending and a
pending verdict counts as an error in the whole-squad holdout re-check.
"""
from collections import Counter
from itertools import combinations
from math import fsum

from src.domain.algorithm import LABELS


# Original input ranges from the observation contract. Fillings never leave
# these bounds.
FIELD_RANGES = {
    "lead_sync_ms": (-300.0, 300.0),
    "stance_drift_cm": (-40.0, 40.0),
    "arm_timing_ms": (-400.0, 400.0),
    "body_angle_deg": (0.0, 120.0),
    "light_index": (0.0, 100.0),
    "splash_area": (0.0, 100.0),
    "approach_speed_mps": (0.0, 5.0),
}
NEIGHBORS = 5


def fit_scaling(train_rows, approved_fields):
    """Min/max per approved field over the training crews (range scaling)."""
    scaling = {}
    for field in approved_fields:
        values = [row[field] for row in train_rows]
        low, high = min(values), max(values)
        scale = high - low if high > low else 1.0
        scaling[field] = {"min": low, "scale": scale}
    return scaling


def scale_value(field, value, scaling):
    return (value - scaling[field]["min"]) / scaling[field]["scale"]


def build_train_points(train_rows, approved_fields, scaling):
    points, labels = [], []
    for row in train_rows:
        points.append(tuple(scale_value(field, row[field], scaling) for field in approved_fields))
        labels.append(row["outcome"])
    return points, labels


def _nearest(point, train_points, train_labels, k=NEIGHBORS):
    ranked = sorted(
        (fsum(abs(a - b) for a, b in zip(point, candidate)), index, train_labels[index])
        for index, candidate in enumerate(train_points)
    )[:k]
    return ranked


def classify(point, train_points, train_labels, k=NEIGHBORS):
    """Five-nearest-neighbour vote with the same deterministic tie rule as
    the ReliefF holdout: the earliest candidate among the modal labels wins.
    """
    ranked = _nearest(point, train_points, train_labels, k)
    votes = Counter(item[2] for item in ranked)
    winner = next(item[2] for item in ranked if votes[item[2]] == max(votes.values()))
    return winner, [
        {"distance": round(distance, 8), "label": label} for distance, _index, label in ranked
    ]


def _distance_interval(query_point, train_point, missing_indexes, column_ranges):
    """Exact [minimum, maximum] L1 distance as the missing coordinates vary.

    A present coordinate contributes a fixed term. A missing coordinate
    contributes |x - c_j| over an interval, whose exact range is
    [max(0, max(low-c_j, c_j-high)), max(c_j-low, high-c_j)]; L1 terms add,
    so the per-coordinate intervals sum into the overall distance interval.
    """
    lower = upper = 0.0
    missing = set(missing_indexes)
    for column, (query_coord, train_coord) in enumerate(zip(query_point, train_point)):
        if column in missing:
            low, high = column_ranges[column]
            lower += max(0.0, max(low - train_coord, train_coord - high))
            upper += max(train_coord - low, high - train_coord)
        else:
            term = abs(query_coord - train_coord)
            lower += term
            upper += term
    return lower, upper


def _scaled_ranges(missing_fields, scaling):
    ranges = {}
    for field in missing_fields:
        low_raw, high_raw = FIELD_RANGES[field]
        low = scale_value(field, low_raw, scaling)
        high = scale_value(field, high_raw, scaling)
        ranges[field] = (min(low, high), max(low, high))
    return ranges


def _distance_intervals(readings, missing_fields, approved_fields, scaling, train_points):
    missing_indexes = [index for index, field in enumerate(approved_fields)
                       if field in missing_fields]
    scaled_ranges = _scaled_ranges(missing_fields, scaling)
    column_ranges = {
        index: scaled_ranges[approved_fields[index]] for index in missing_indexes
    }
    # Present coordinates are fixed; missing ones are parked at a box corner
    # because their real contribution is captured by the intervals.
    query_point = []
    for index, field in enumerate(approved_fields):
        if field in readings:
            query_point.append(scale_value(field, readings[field], scaling))
        else:
            query_point.append(column_ranges[index][0])
    intervals = [
        _distance_interval(query_point, train_point, missing_indexes, column_ranges)
        for train_point in train_points
    ]
    return intervals


def feasible_neighbor_counts(intervals, train_labels, k=NEIGHBORS):
    """Per-label count of training points that can still enter the k nearest.

    A point can occupy a k-nearest slot unless at least ``k`` other points are
    always strictly closer (their maximum distance is below its minimum).
    """
    feasible = Counter()
    for candidate_index, (cand_low, _cand_high) in enumerate(intervals):
        always_closer = sum(
            1 for other_index, (_other_low, other_high) in enumerate(intervals)
            if other_index != candidate_index and other_high < cand_low - 1e-12
        )
        if always_closer < k:
            feasible[train_labels[candidate_index]] += 1
    return feasible


def worst_case_labels(readings, missing_fields, approved_fields, scaling,
                      train_points, train_labels, k=NEIGHBORS):
    """Conservative envelope of labels the k-nearest-neighbour vote can reach.

    Exact L1 distance intervals bound every neighbour's distance over the whole
    legal filling box. A label needs at least two feasible neighbours to be a
    possible winner: a single vote can never form a plurality among three
    classes in a five-neighbour vote, so any label below that count is safely
    excluded. The rule is sound (verified against exhaustive grids) while
    being tighter than admitting every individually feasible label.
    """
    intervals = _distance_intervals(
        readings, missing_fields, approved_fields, scaling, train_points)
    counts = feasible_neighbor_counts(intervals, train_labels, k)
    possible = {label for label, count in counts.items() if count >= 2}
    return possible, intervals


def robust_verdict(readings, missing_fields, approved_fields, scaling, train_points, train_labels):
    """Return the shared label plus evidence, or a pending verdict.

    ``readings`` holds the present values (approved fields already annotated).
    Missing approved fields are swept across their full original ranges using
    exact distance intervals; the verdict signs only when every legal filling
    yields the same five-nearest-neighbour label.
    """
    if not missing_fields:
        point = tuple(scale_value(field, readings[field], scaling) for field in approved_fields)
        label, neighbors = classify(point, train_points, train_labels)
        return {
            "status": "signable", "predicted_label": label,
            "missing_fields": [], "evaluations_checked": 1,
            "evidence": [{"filling": {}, "label": label, "neighbors": neighbors}],
        }
    labels, intervals = worst_case_labels(
        readings, missing_fields, approved_fields, scaling, train_points, train_labels,
    )
    evidence = [
        {"train_index": index, "distance_min": round(low, 8),
         "distance_max": round(high, 8), "label": train_labels[index]}
        for index, (low, high) in enumerate(sorted(intervals, key=lambda item: item[0]))
    ]
    if len(labels) == 1:
        label = next(iter(labels))
        return {
            "status": "signable", "predicted_label": label,
            "missing_fields": list(missing_fields), "evaluations_checked": len(intervals),
            "evidence": evidence,
        }
    return {
        "status": "pending", "predicted_label": None,
        "missing_fields": list(missing_fields), "evaluations_checked": len(intervals),
        "candidate_labels": sorted(labels), "evidence": evidence,
    }


def _squad_split(rows):
    """Mirror the ReliefF split so validation stays on unseen squads."""
    squads = sorted({row["squad"] for row in rows})
    test_squads = set(squads[::4])
    train = [row for row in rows if row["squad"] not in test_squads]
    holdout = [row for row in rows if row["squad"] in test_squads]
    train.sort(key=lambda row: row["id"])
    holdout.sort(key=lambda row: row["id"])
    return train, holdout, sorted(test_squads)


def validate_pattern(dataset_rows, missing_pattern, approved_fields):
    """Whole-squad holdout for one missing-field combination.

    Every held-out record is treated as if the pattern fields were missing.
    A pending (non-unanimous) verdict is scored as a miss. The metric is the
    mean per-label recall, identical to the ReliefF handoff metric. An empty
    pattern is the fully annotated baseline and always uses single points.
    """
    missing = [field for field in missing_pattern if field in approved_fields]
    unknown = set(missing_pattern) - set(approved_fields)
    if unknown:
        raise ValueError(f"Missing-pattern fields must be approved: {sorted(unknown)}.")
    train, holdout, test_squads = _squad_split(dataset_rows)
    counts = Counter(row["outcome"] for row in holdout)
    if any(counts[label] < 2 for label in LABELS):
        raise ValueError("The crew split leaves too few holdout examples.")
    scaling = fit_scaling(train, approved_fields)
    train_points, train_labels = build_train_points(train, approved_fields, scaling)
    correct = Counter()
    pending = 0
    for row in holdout:
        readings = {field: row[field] for field in approved_fields if field not in missing}
        verdict = robust_verdict(readings, missing, approved_fields, scaling, train_points, train_labels)
        if verdict["status"] == "signable" and verdict["predicted_label"] == row["outcome"]:
            correct[row["outcome"]] += 1
        else:
            pending += 1 if verdict["status"] == "pending" else 0
    balanced_accuracy = fsum(correct[label] / counts[label] for label in LABELS) / len(LABELS)
    return {
        "missing_pattern": list(missing_pattern),
        "holdout_squads": test_squads,
        "holdout_by_label": dict(counts),
        "correct_by_label": {label: correct[label] for label in LABELS},
        "pending_verdicts": pending,
        "balanced_accuracy": round(balanced_accuracy, 6),
    }


def all_missing_patterns(approved_fields):
    """Every non-empty subset of approved fields, smallest masks first."""
    return [
        tuple(combo)
        for width in range(1, len(approved_fields) + 1)
        for combo in combinations(approved_fields, width)
    ]


def pattern_key(missing_fields, approved_fields):
    """Canonical ordering for a missing-field mask: the approved-field order.

    Patterns are generated in that order, so lookups must normalise the same
    way regardless of how a caller happened to list the missing fields.
    """
    wanted = set(missing_fields)
    return tuple(field for field in approved_fields if field in wanted)
