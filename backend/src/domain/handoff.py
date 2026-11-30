"""Choose which annotation tasks fit in one capture session's time budget."""
from itertools import combinations
from math import fsum


def plan(records, capacity):
    candidates = sorted((record for record in records if record["recommended"]), key=lambda record: record["rank"])
    bundles = [bundle for size in range(len(candidates) + 1) for bundle in combinations(candidates, size)
               if sum(item["annotation_units"] for item in bundle) <= capacity]
    selected = max(bundles, key=lambda bundle: (fsum(item["relieff_weight"] for item in bundle),
                                                -sum(item["annotation_units"] for item in bundle),
                                                tuple(-item["rank"] for item in bundle)))
    spent = sum(item["annotation_units"] for item in selected)
    selected_ids = {item["id"] for item in selected}
    return {"items": [{"id": item["id"], "instrument": item["instrument"], "instruction": item["annotation_task"],
                       "review": item["review"], "annotation_units": item["annotation_units"]} for item in selected],
            "capacity_unit": "five_minute_annotation_block", "allocated_minutes": spent * 5,
            "remaining_minutes": (capacity - spent) * 5,
            "camera_sources": sorted({item["instrument"] for item in selected}),
            "deferred_fields": [item["id"] for item in candidates if item["id"] not in selected_ids]}
