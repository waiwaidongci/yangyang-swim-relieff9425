"""Business workflow for robust partial-video annotation."""
from src.database import pool
from src.domain import imputation, scheduling
from src.domain.algorithm import CHANNELS
from src.domain.decision import RULE
from src.enums import RunState, Verdict
from src.errors import Problem
from src.models import annotation, audit, datasets, reviews, runs


def _duration_minutes(field):
    # annotation_units in CHANNELS are five-minute annotation blocks.
    return CHANNELS[field][1] * 5


def _approved_run(conn, run_id):
    run = runs.retrieve(conn, run_id)
    if run is None:
        raise Problem(404, "run_missing", "Run was not found.")
    if run["state"] != RunState.SUCCEEDED:
        raise Problem(409, "run_not_complete", "The ledger requires a successful run.")
    review = reviews.retrieve(conn, run_id)
    if review is None or review["verdict"] != Verdict.APPROVE:
        raise Problem(409, "release_not_approved", "The ledger requires an approved run.")
    return run, review


def create_ledger(run_id, data, actor_id):
    with pool.connection() as conn:
        run, _review = _approved_run(conn, run_id)
        if annotation.get_ledger_by_run(conn, run_id) is not None:
            raise Problem(409, "ledger_exists", "This run already has an annotation ledger.")
        dataset = datasets.retrieve(conn, run["dataset_id"])
        approved_fields = run["report"]["diagnostics"]["selected_fields"]
        # Whole-squad holdout re-check for every missing-field combination.
        # A pending verdict counts as a miss; only masks over the threshold
        # (the original handoff line) are adopted. The empty mask is the
        # fully annotated baseline.
        masks = [()] + list(imputation.all_missing_patterns(approved_fields))
        patterns = []
        for mask in masks:
            result = imputation.validate_pattern(dataset["rows"], mask, approved_fields)
            result["adopted"] = result["balanced_accuracy"] >= RULE["threshold"]
            patterns.append(result)
        train, _holdout, _squads = imputation._squad_split(dataset["rows"])
        scaling = imputation.fit_scaling(train, approved_fields)
        train_points, train_labels = imputation.build_train_points(train, approved_fields, scaling)
        ledger = annotation.create_ledger(
            conn, run_id, run["dataset_id"], data.capacity_minutes, approved_fields,
            train_points, train_labels, scaling,
            {"threshold": RULE["threshold"], "patterns": patterns}, actor_id,
        )
        annotation.insert_patterns(conn, ledger["id"], patterns)
        annotation.add_event(conn, ledger["id"], actor_id, "ledger.opened", str(ledger["id"]),
                             {"capacity_minutes": data.capacity_minutes, "patterns": len(patterns)})
        audit.record(conn, actor_id, "ledger.opened", ledger["id"],
                     {"run_id": str(run_id), "capacity_minutes": data.capacity_minutes})
        return _detail(conn, ledger)


def _detail(conn, ledger):
    return {
        **ledger,
        "remaining_minutes": ledger["capacity_minutes"]
        - ledger["reserved_minutes"] - ledger["settled_minutes"],
    }


def get_ledger(run_id):
    with pool.connection() as conn:
        ledger = annotation.get_ledger_by_run(conn, run_id)
        if ledger is None:
            raise Problem(404, "ledger_missing", "No annotation ledger exists for this run.")
        return _detail(conn, ledger)


def _load_ledger(conn, run_id, lock=True):
    ledger = annotation.get_ledger_by_run(conn, run_id, lock=lock)
    if ledger is None:
        raise Problem(404, "ledger_missing", "No annotation ledger exists for this run.")
    return ledger


def add_partial(run_id, data, actor_id):
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id)
        try:
            data.constrained(ledger["approved_fields"])
        except ValueError as error:
            raise Problem(422, "invalid_partial", str(error)) from None
        # Range-check every supplied reading against the original contract.
        for field, value in data.readings.items():
            bounds = imputation.FIELD_RANGES[field]
            if not bounds[0] <= value <= bounds[1]:
                raise Problem(422, "reading_out_of_range",
                              f"{field} must stay within {bounds[0]}..{bounds[1]}.")
        if annotation.get_partial(conn, ledger["id"], data.observation_ref) is not None:
            raise Problem(409, "partial_exists", "That observation already has a partial record.")
        partial = annotation.add_partial(
            conn, ledger["id"], data.observation_ref, data.squad, data.readings, actor_id,
        )
        created = []
        for field in ledger["approved_fields"]:
            if field not in data.readings:
                task = annotation.add_task(conn, ledger["id"], partial["id"], field,
                                           _duration_minutes(field))
                created.append(task)
        annotation.add_event(conn, ledger["id"], actor_id, "partial.recorded",
                             data.observation_ref,
                             {"missing_fields": [task["field_name"] for task in created]})
        audit.record(conn, actor_id, "partial.recorded", partial["id"],
                     {"ledger_id": str(ledger["id"]), "tasks": len(created)})
        return {"partial_id": partial["id"], "tasks": created}


def list_tasks(run_id):
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id, lock=False)
        tasks = annotation.list_tasks(conn, ledger["id"])
        partials = {row["id"]: row for row in annotation.list_partials(conn, ledger["id"])}
        return [
            {
                "id": task["id"],
                "observation_ref": partials[task["observation_id"]]["observation_ref"],
                "field_name": task["field_name"],
                "duration_minutes": task["duration_minutes"],
                "state": task["state"],
                "actual_minutes": task["actual_minutes"],
                "updated_at": task["updated_at"],
            }
            for task in tasks
        ]


def claim_task(run_id, task_id, data, actor_id):
    """Claim one annotation task. Repeating the same claim key is idempotent
    and never reserves the task's minutes twice."""
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id)  # row lock serialises this ledger
        task = annotation.get_task(conn, task_id, lock=True)
        if task is None or task["ledger_id"] != ledger["id"]:
            raise Problem(404, "task_missing", "Annotation task was not found in this ledger.")
        existing = annotation.find_claim_by_key(conn, data.claim_key)
        if existing is not None:
            if existing["task_id"] != task_id:
                # The idempotency key already reserves another task's minutes.
                raise Problem(409, "claim_key_reused",
                              "This claim key already reserves another annotation task.")
            # Retried claim on the same task: return the original reservation,
            # no new minutes.
            annotation.add_event(conn, ledger["id"], actor_id, "task.claim_retried", str(task_id),
                                 {"claim_key": data.claim_key})
            return {"task_id": task_id, "state": task["state"], "claim_id": existing["id"],
                    "reserved_minutes": existing["reserved_minutes"], "idempotent_replay": True}
        if task["state"] not in ("pending",):
            raise Problem(409, "task_not_claimable", f"Task is {task['state']} and cannot be claimed.")
        remaining = (ledger["capacity_minutes"]
                     - ledger["reserved_minutes"] - ledger["settled_minutes"])
        if task["duration_minutes"] > remaining:
            raise Problem(409, "budget_exhausted",
                          "Remaining minutes cannot cover this annotation task.")
        claim = annotation.add_claim(conn, task_id, data.claim_key, actor_id,
                                     task["duration_minutes"])
        annotation.update_task_state(conn, task_id, "claimed")
        annotation.adjust_reserved(conn, ledger["id"], task["duration_minutes"])
        annotation.add_event(conn, ledger["id"], actor_id, "task.claimed", str(task_id),
                             {"claim_key": data.claim_key,
                              "reserved_minutes": task["duration_minutes"]})
        audit.record(conn, actor_id, "task.claimed", task_id,
                     {"ledger_id": str(ledger["id"]), "minutes": task["duration_minutes"]})
        return {"task_id": task_id, "state": "claimed", "claim_id": claim["id"],
                "reserved_minutes": claim["reserved_minutes"], "idempotent_replay": False}


def report_consumption(run_id, task_id, data, actor_id):
    """A claimed task comes back with its real usage. Reservation is released,
    actual minutes settle, and the measured value fills the reading."""
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id)
        task = annotation.get_task(conn, task_id, lock=True)
        if task is None or task["ledger_id"] != ledger["id"]:
            raise Problem(404, "task_missing", "Annotation task was not found in this ledger.")
        if task["state"] not in ("claimed", "bad_pending"):
            raise Problem(409, "task_not_open", f"Task is {task['state']}; no consumption accepted.")
        if data.actual_minutes > task["duration_minutes"]:
            raise Problem(422, "consumption_over_limit",
                          f"Actual minutes cannot exceed {task['duration_minutes']}.")
        bounds = imputation.FIELD_RANGES[task["field_name"]]
        if not bounds[0] <= data.value <= bounds[1]:
            raise Problem(422, "reading_out_of_range",
                          f"{task['field_name']} must stay within {bounds[0]}..{bounds[1]}.")
        partial = annotation.get_partial_by_id(conn, task["observation_id"], lock=True)
        readings = dict(partial["readings"])
        readings[task["field_name"]] = data.value
        annotation.update_readings(conn, partial["id"], readings)
        annotation.update_task_state(conn, task_id, "completed", data.actual_minutes)
        # Release the full reservation, book the real usage.
        annotation.settle_minutes(
            conn, ledger["id"], -task["duration_minutes"], data.actual_minutes,
        )
        annotation.add_event(conn, ledger["id"], actor_id, "task.consumed", str(task_id),
                             {"reserved": task["duration_minutes"],
                              "actual_minutes": data.actual_minutes})
        audit.record(conn, actor_id, "task.consumed", task_id,
                     {"actual_minutes": data.actual_minutes})
        return {"task_id": task_id, "state": "completed",
                "actual_minutes": data.actual_minutes, "readings": readings}


def register_bad_clip(run_id, data, actor_id):
    """Late bad clips enter the ledger. Unclaimed tasks are withdrawn at no
    cost; already claimed tasks stay reserved and await real usage to settle."""
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id)  # lock orders registrations vs claims
        partial = annotation.get_partial(conn, ledger["id"], data.observation_ref, lock=True)
        if partial is None:
            raise Problem(404, "partial_missing", "The partial observation was not found.")
        if data.field_name is not None and data.field_name not in ledger["approved_fields"]:
            raise Problem(422, "unknown_field", "field_name must be an approved field.")
        targets = [
            task for task in annotation.list_tasks(conn, ledger["id"])
            if task["observation_id"] == partial["id"]
            and (data.field_name is None or task["field_name"] == data.field_name)
            and task["state"] in ("pending", "claimed", "bad_pending")
        ]
        if not targets:
            raise Problem(409, "no_open_task", "No open annotation task matches that bad clip.")
        bad = annotation.add_bad_clip(conn, ledger["id"], partial["id"], data.field_name,
                                      data.note, actor_id)
        effects = []
        for task in targets:
            if task["state"] == "pending":
                annotation.update_task_state(conn, task["id"], "void")
                effects.append({"task_id": str(task["id"]), "field_name": task["field_name"],
                                "effect": "withdrawn", "minutes_returned": 0})
            else:
                # claimed or bad_pending: keep the reservation until real usage.
                annotation.update_task_state(conn, task["id"], "bad_pending")
                effects.append({"task_id": str(task["id"]), "field_name": task["field_name"],
                                "effect": "awaiting_actual_usage",
                                "reserved_minutes": task["duration_minutes"]})
        annotation.add_event(conn, ledger["id"], actor_id, "bad_clip.registered",
                             data.observation_ref,
                             {"field_name": data.field_name, "effects": effects})
        audit.record(conn, actor_id, "bad_clip.registered", bad["id"],
                     {"ledger_id": str(ledger["id"]), "tasks": len(effects)})
        return {"bad_clip_id": bad["id"], "effects": effects}


def plan(run_id):
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id, lock=False)
        observations = annotation.list_partials(conn, ledger["id"])
        tasks = annotation.list_tasks(conn, ledger["id"])
        result = scheduling.re_plan(ledger, observations, tasks, RULE["threshold"])
        return result


def sign(run_id, observation_ref, actor_id):
    """Freeze the verdict only when every legal filling of the missing
    approved fields yields the same label. The snapshot is immutable."""
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id)
        partial = annotation.get_partial(conn, ledger["id"], observation_ref, lock=True)
        if partial is None:
            raise Problem(404, "partial_missing", "The partial observation was not found.")
        existing = annotation.get_signing_for_observation(conn, partial["id"])
        if existing is not None:
            raise Problem(409, "verdict_finalized", "This handoff verdict is already stored.")
        missing = [field for field in ledger["approved_fields"]
                   if field not in partial["readings"]]
        key = imputation.pattern_key(missing, ledger["approved_fields"])
        pattern_adopted = next(
            (pattern["adopted"] for pattern in ledger["pattern_report"]["patterns"]
             if imputation.pattern_key(pattern["missing_pattern"], ledger["approved_fields"]) == key),
            False,
        )
        verdict = imputation.robust_verdict(
            partial["readings"], missing, ledger["approved_fields"], ledger["scaling"],
            [tuple(point) for point in ledger["train_points"]],
            list(ledger["train_labels"]),
        )
        if verdict["status"] != "signable":
            raise Problem(409, "verdict_pending",
                          "Fillings within the original ranges disagree; the handoff cannot be signed.")
        if missing and not pattern_adopted:
            raise Problem(409, "pattern_not_adopted",
                          "The missing-field combination did not clear the whole-squad holdout line.")
        if missing:
            # Interval envelope: record the bounded distance of every neighbour.
            basis_evidence = verdict["evidence"]
        else:
            # Fully annotated: the single deterministic five-neighbour vote.
            basis_evidence = verdict["evidence"][0]["neighbors"]
        basis = {
            "neighbors": basis_evidence,
            "evaluations_checked": verdict["evaluations_checked"],
            "missing_fields": verdict["missing_fields"],
            "missing_pattern_adopted": pattern_adopted,
            "dataset_sha256": _dataset_checksum(conn, ledger),
            "approved_fields": ledger["approved_fields"],
            "threshold": RULE["threshold"],
        }
        saved = annotation.add_signing(
            conn, ledger["id"], partial["id"], verdict["predicted_label"],
            dict(partial["readings"]), basis, actor_id,
        )
        annotation.add_event(conn, ledger["id"], actor_id, "handoff.signed", observation_ref,
                             {"label": verdict["predicted_label"]})
        audit.record(conn, actor_id, "handoff.signed", saved["id"],
                     {"ledger_id": str(ledger["id"]), "label": verdict["predicted_label"]})
        return {
            "signing_id": saved["id"], "observation_ref": observation_ref,
            "predicted_label": verdict["predicted_label"],
            "readings": dict(partial["readings"]), "basis": basis,
        }


def _dataset_checksum(conn, ledger):
    dataset = datasets.retrieve(conn, ledger["dataset_id"])
    return dataset["checksum"]


def list_signings(run_id):
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id, lock=False)
        return annotation.list_signings(conn, ledger["id"])


def list_bad_clips(run_id):
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id, lock=False)
        return annotation.list_bad_clips(conn, ledger["id"])


def list_events(run_id):
    with pool.connection() as conn:
        ledger = _load_ledger(conn, run_id, lock=False)
        return annotation.list_events(conn, ledger["id"])
