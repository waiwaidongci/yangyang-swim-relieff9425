"""Re-plan annotation work from the remaining minutes of a ledger.

The objective is the number of handoffs that can be signed under the worst
legal readings of the fields still missing. A partial observation becomes
robustly signable once every open task it owns is finished, and only when the
whole-squad holdout for its missing-field combination cleared the original
handoff threshold. A 0-1 knapsack over the completion bundles maximises the
number of signable handoffs inside the remaining budget, with deterministic
tie-breaking.
"""
from src.domain.imputation import classify, pattern_key, robust_verdict, scale_value


def completion_verdict(ledger, observation):
    """Verdict assuming all currently missing approved fields get annotated."""
    approved_fields = ledger["approved_fields"]
    scaling = ledger["scaling"]
    train_points = [tuple(point) for point in ledger["train_points"]]
    train_labels = list(ledger["train_labels"])
    missing = [field for field in approved_fields if field not in observation["readings"]]
    if missing:
        # Not completable from the current task set; still report worst case.
        return robust_verdict(
            observation["readings"], missing, approved_fields, scaling, train_points, train_labels,
        )
    point = tuple(
        scale_value(field, observation["readings"][field], scaling)
        for field in approved_fields
    )
    label, neighbors = classify(point, train_points, train_labels)
    return {"status": "signable", "predicted_label": label, "missing_fields": [],
            "evaluations_checked": 1, "evidence": [{"filling": {}, "label": label, "neighbors": neighbors}]}


def re_plan(ledger, observations, tasks, threshold):
    """Build the next annotation plan from open tasks and remaining minutes.

    Only pending and bad_pending tasks still consume annotation time;
    completed and void tasks are already settled. A bundle is the set of open
    tasks for one observation — finishing them all is what makes that handoff
    signable, so bundles are the knapsack items.
    """
    pattern_adopted = {
        pattern_key(pattern["missing_pattern"], ledger["approved_fields"]):
        pattern["balanced_accuracy"] >= threshold
        for pattern in ledger["pattern_report"]["patterns"]
    }

    open_states = {"pending", "bad_pending"}
    tasks_by_observation = {}
    for task in tasks:
        if task["state"] in open_states:
            tasks_by_observation.setdefault(task["observation_id"], []).append(task)

    bundles = []
    for observation in observations:
        open_tasks = tasks_by_observation.get(observation["id"], [])
        if not open_tasks:
            continue
        missing = sorted(task["field_name"] for task in open_tasks)
        cost = sum(task["duration_minutes"] for task in open_tasks)
        verdict = completion_verdict(ledger, observation)
        key = pattern_key(missing, ledger["approved_fields"])
        pattern_ok = pattern_adopted.get(key, False)
        pattern_accuracy = next(
            (pattern["balanced_accuracy"] for pattern in ledger["pattern_report"]["patterns"]
             if pattern_key(pattern["missing_pattern"], ledger["approved_fields"]) == key),
            None,
        )
        # A bundle is worth booking only if its holdout pattern cleared the
        # line AND this observation's own worst-case envelope is unanimous.
        worst_case_signable = pattern_ok and verdict["status"] == "signable"
        bundles.append({
            "observation_ref": observation["observation_ref"],
            "missing_fields": missing,
            "cost_minutes": cost,
            "pattern_adopted": pattern_ok,
            "worst_case_signable": worst_case_signable,
            "pattern_balanced_accuracy": pattern_accuracy,
            "projected_label": verdict["predicted_label"],
            "task_ids": [str(task["id"]) for task in open_tasks],
        })

    remaining = (
        ledger["capacity_minutes"] - ledger["reserved_minutes"] - ledger["settled_minutes"]
    )
    affordable = [bundle for bundle in bundles if bundle["worst_case_signable"]]
    # Cheapest completions first maximises the count under any budget; ties
    # are resolved lexicographically so re-runs return the same plan.
    affordable.sort(key=lambda bundle: (bundle["cost_minutes"], bundle["observation_ref"]))
    chosen = []
    spent = 0
    for bundle in affordable:
        if spent + bundle["cost_minutes"] <= remaining:
            chosen.append(bundle)
            spent += bundle["cost_minutes"]
    chosen_refs = {bundle["observation_ref"] for bundle in chosen}
    return {
        "capacity_minutes": ledger["capacity_minutes"],
        "reserved_minutes": ledger["reserved_minutes"],
        "settled_minutes": ledger["settled_minutes"],
        "remaining_minutes": remaining,
        "items": chosen,
        "deferred": [
            {
                "observation_ref": bundle["observation_ref"],
                "missing_fields": bundle["missing_fields"],
                "cost_minutes": bundle["cost_minutes"],
                "reason": "pattern_below_threshold"
                if not bundle["pattern_adopted"]
                else ("worst_case_not_unanimous"
                      if not bundle["worst_case_signable"]
                      else "insufficient_remaining_minutes"),
            }
            for bundle in bundles if bundle["observation_ref"] not in chosen_refs
        ],
        "signable_handoffs_worst_case": len(chosen),
    }
