"""Rank relay capture measurements using multiclass ReliefF on training crews."""
from collections import Counter
from math import fsum, isclose


CHANNELS = {
    "lead_sync_ms": ("timing_gate", 1, "read_touch_and_launch_timestamps"),
    "stance_drift_cm": ("side_camera", 2, "mark_heel_shift_near_the_start"),
    "arm_timing_ms": ("side_camera", 3, "mark_first_forward_arm_frame"),
    "body_angle_deg": ("side_camera", 3, "mark_trunk_angle_at_launch"),
    "light_index": ("pool_camera", 1, "record_lane_illumination"),
    "splash_area": ("pool_camera", 2, "outline_surface_disturbance"),
    "approach_speed_mps": ("pool_camera", 2, "time_the_last_meter_of_approach"),
}
LABELS = ("early", "on_time", "late")


def _differences(left, right):
    return tuple(abs(a - b) for a, b in zip(left, right))


def _scaled_points(train, holdout):
    values = [[row[field] for field in CHANNELS] for row in train]
    minimum = [min(column) for column in zip(*values)]
    maximum = [max(column) for column in zip(*values)]
    scales = [high - low if high > low else 1.0 for high, low in zip(maximum, minimum)]

    def point(row):
        return tuple((row[field] - low) / scale for field, low, scale in zip(CHANNELS, minimum, scales))

    return [point(row) for row in train], [point(row) for row in holdout]


def _fit_weights(points, targets, k):
    counts = Counter(targets)
    weights = [0.0] * len(CHANNELS)
    for index, point in enumerate(points):
        label = targets[index]
        distances = {value: [] for value in LABELS}
        for other, other_point in enumerate(points):
            if index != other:
                diff = _differences(point, other_point)
                distances[targets[other]].append((fsum(diff), other, diff))
        for other_label, candidates in distances.items():
            nearest = sorted(candidates)[:k]
            influence = -1.0 if other_label == label else counts[other_label] / (len(points) - counts[label])
            for channel in range(len(weights)):
                weights[channel] += influence * fsum(item[2][channel] for item in nearest) / len(nearest)
    return [weight / len(points) for weight in weights]


def _balanced_accuracy(train, fitted, holdout, targets, selected):
    correct = Counter()
    counts = Counter(targets)
    for point, label in zip(holdout, targets):
        neighbors = sorted(
            (fsum(abs(point[column] - candidate[column]) for column in selected), index, fitted[index])
            for index, candidate in enumerate(train)
        )[:5]
        votes = Counter(candidate[2] for candidate in neighbors)
        winner = next(candidate[2] for candidate in neighbors if votes[candidate[2]] == max(votes.values()))
        correct[label] += winner == label
    return fsum(correct[label] / counts[label] for label in LABELS) / len(LABELS)


def evaluate(rows, params):
    squads = sorted({row["squad"] for row in rows})
    if len(squads) < 4 or {row["outcome"] for row in rows} != set(LABELS):
        raise ValueError("Supply at least four training squads and all three exchange labels: early, on_time, late.")
    test_squads = set(squads[::4])
    train = [row for row in rows if row["squad"] not in test_squads]
    holdout = [row for row in rows if row["squad"] in test_squads]
    train.sort(key=lambda row: row["id"])
    holdout.sort(key=lambda row: row["id"])
    labels = [row["outcome"] for row in train]
    targets = [row["outcome"] for row in holdout]
    training_counts, holdout_counts = Counter(labels), Counter(targets)
    if min(training_counts[label] for label in LABELS) < params.neighbors + 1 or min(holdout_counts[label] for label in LABELS) < 2:
        raise ValueError("The crew split leaves too few same-outcome neighbors or holdout examples.")
    points, holdout_points = _scaled_points(train, holdout)
    weights = _fit_weights(points, labels, params.neighbors)
    order = sorted(range(len(weights)), key=lambda index: (-weights[index], index))
    picked = [index for index in order[:3] if weights[index] > 0.0]
    if not picked:
        raise ValueError("No recorded measurement distinguishes the exchange phases in the training crews.")
    score = _balanced_accuracy(points, labels, holdout_points, targets, picked)
    baseline = _balanced_accuracy(points, labels, holdout_points, targets, range(len(weights)))
    records = []
    for rank, index in enumerate(order, 1):
        field = tuple(CHANNELS)[index]
        instrument, units, task = CHANNELS[field]
        records.append({"id": field, "relieff_weight": round(weights[index], 8), "rank": rank,
                        "recommended": index in picked, "instrument": instrument, "annotation_units": units,
                        "annotation_task": task,
                        "review": bool((index in picked and weights[index] < 0.05) or
                                       (index not in picked and isclose(weights[index], weights[picked[-1]], abs_tol=0.02)))})
    return {
        "metrics": {"holdout_balanced_accuracy": round(score, 6), "all_channel_balanced_accuracy": round(baseline, 6)},
        "diagnostics": {"neighbors_per_class": params.neighbors, "holdout_squads": sorted(test_squads),
                        "training_by_label": dict(training_counts), "holdout_by_label": dict(holdout_counts),
                        "selected_fields": [record["id"] for record in records if record["recommended"]]},
        "records": records,
    }
