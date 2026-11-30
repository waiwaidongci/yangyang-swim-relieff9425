"""Persistence for the annotation ledger and its task lifecycle."""
from uuid import uuid4

from psycopg.types.json import Jsonb


LEDGER_SUMMARY = (
    "id, run_id, dataset_id, capacity_minutes, reserved_minutes, settled_minutes, "
    "approved_fields, created_by, created_at"
)


def create_ledger(conn, run_id, dataset_id, capacity_minutes, approved_fields,
                  train_points, train_labels, scaling, pattern_report, actor):
    return conn.execute(
        f"""INSERT INTO annotation_ledgers(id,run_id,dataset_id,capacity_minutes,
        approved_fields,train_points,train_labels,scaling,pattern_report,created_by)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING {LEDGER_SUMMARY}""",
        (uuid4(), run_id, dataset_id, capacity_minutes, Jsonb(approved_fields),
         Jsonb(train_points), Jsonb(train_labels), Jsonb(scaling), Jsonb(pattern_report), actor),
    ).fetchone()


def get_ledger_by_run(conn, run_id, lock=False):
    suffix = " FOR UPDATE" if lock else ""
    return conn.execute(
        f"SELECT * FROM annotation_ledgers WHERE run_id=%s{suffix}", (run_id,),
    ).fetchone()


def get_ledger(conn, ledger_id, lock=False):
    suffix = " FOR UPDATE" if lock else ""
    return conn.execute(
        f"SELECT * FROM annotation_ledgers WHERE id=%s{suffix}", (ledger_id,),
    ).fetchone()


def add_event(conn, ledger_id, actor, action, target, details=None):
    return conn.execute(
        """INSERT INTO ledger_events(ledger_id,actor_id,action,target,details)
        VALUES (%s,%s,%s,%s,%s) RETURNING id, created_at""",
        (ledger_id, actor, action, target, Jsonb(details or {})),
    ).fetchone()


def list_events(conn, ledger_id):
    return conn.execute(
        """SELECT e.id, e.action, e.target, e.details, e.created_at, u.username AS actor
        FROM ledger_events e LEFT JOIN users u ON u.id=e.actor_id
        WHERE e.ledger_id=%s ORDER BY e.id""",
        (ledger_id,),
    ).fetchall()


def insert_patterns(conn, ledger_id, patterns):
    for pattern in patterns:
        conn.execute(
            """INSERT INTO pattern_validations(id,ledger_id,missing_pattern,holdout_squads,
            balanced_accuracy,adopted) VALUES (%s,%s,%s,%s,%s,%s)""",
            (uuid4(), ledger_id, Jsonb(pattern["missing_pattern"]), Jsonb(pattern["holdout_squads"]),
             pattern["balanced_accuracy"], pattern["adopted"]),
        )


def list_patterns(conn, ledger_id):
    return conn.execute(
        """SELECT missing_pattern, holdout_squads, balanced_accuracy, adopted
        FROM pattern_validations WHERE ledger_id=%s
        ORDER BY jsonb_array_length(missing_pattern), missing_pattern::text""",
        (ledger_id,),
    ).fetchall()


def add_partial(conn, ledger_id, observation_ref, squad, readings, actor):
    return conn.execute(
        """INSERT INTO partial_observations(id,ledger_id,observation_ref,squad,readings,created_by)
        VALUES (%s,%s,%s,%s,%s,%s) RETURNING *""",
        (uuid4(), ledger_id, observation_ref, squad, Jsonb(readings), actor),
    ).fetchone()


def get_partial(conn, ledger_id, observation_ref, lock=False):
    suffix = " FOR UPDATE" if lock else ""
    return conn.execute(
        f"SELECT * FROM partial_observations WHERE ledger_id=%s AND observation_ref=%s{suffix}",
        (ledger_id, observation_ref),
    ).fetchone()


def get_partial_by_id(conn, partial_id, lock=False):
    suffix = " FOR UPDATE" if lock else ""
    return conn.execute(
        f"SELECT * FROM partial_observations WHERE id=%s{suffix}", (partial_id,),
    ).fetchone()


def update_readings(conn, partial_id, readings):
    return conn.execute(
        "UPDATE partial_observations SET readings=%s WHERE id=%s RETURNING *",
        (Jsonb(readings), partial_id),
    ).fetchone()


def list_partials(conn, ledger_id):
    return conn.execute(
        "SELECT * FROM partial_observations WHERE ledger_id=%s ORDER BY observation_ref",
        (ledger_id,),
    ).fetchall()


def add_task(conn, ledger_id, observation_id, field_name, duration_minutes):
    return conn.execute(
        """INSERT INTO annotation_tasks(id,ledger_id,observation_id,field_name,duration_minutes)
        VALUES (%s,%s,%s,%s,%s) RETURNING *""",
        (uuid4(), ledger_id, observation_id, field_name, duration_minutes),
    ).fetchone()


def list_tasks(conn, ledger_id):
    return conn.execute(
        "SELECT * FROM annotation_tasks WHERE ledger_id=%s ORDER BY id", (ledger_id,),
    ).fetchall()


def get_task(conn, task_id, lock=False):
    suffix = " FOR UPDATE" if lock else ""
    return conn.execute(
        f"SELECT * FROM annotation_tasks WHERE id=%s{suffix}", (task_id,),
    ).fetchone()


def update_task_state(conn, task_id, state, actual_minutes=None):
    return conn.execute(
        """UPDATE annotation_tasks SET state=%s,
        actual_minutes=COALESCE(%s, actual_minutes), updated_at=now()
        WHERE id=%s RETURNING *""",
        (state, actual_minutes, task_id),
    ).fetchone()


def find_claim_by_key(conn, claim_key):
    return conn.execute(
        "SELECT * FROM task_claims WHERE claim_key=%s", (claim_key,),
    ).fetchone()


def add_claim(conn, task_id, claim_key, actor, reserved_minutes):
    return conn.execute(
        """INSERT INTO task_claims(id,task_id,claim_key,claimed_by,reserved_minutes)
        VALUES (%s,%s,%s,%s,%s) RETURNING *""",
        (uuid4(), task_id, claim_key, actor, reserved_minutes),
    ).fetchone()


def adjust_reserved(conn, ledger_id, delta):
    return conn.execute(
        "UPDATE annotation_ledgers SET reserved_minutes=reserved_minutes+%s WHERE id=%s RETURNING *",
        (delta, ledger_id),
    ).fetchone()


def settle_minutes(conn, ledger_id, reserved_delta, settled_delta):
    return conn.execute(
        """UPDATE annotation_ledgers
        SET reserved_minutes=reserved_minutes+%s, settled_minutes=settled_minutes+%s
        WHERE id=%s RETURNING *""",
        (reserved_delta, settled_delta, ledger_id),
    ).fetchone()


def add_bad_clip(conn, ledger_id, observation_id, field_name, note, actor):
    return conn.execute(
        """INSERT INTO bad_clips(id,ledger_id,observation_id,field_name,note,registered_by)
        VALUES (%s,%s,%s,%s,%s,%s) RETURNING *""",
        (uuid4(), ledger_id, observation_id, field_name, note, actor),
    ).fetchone()


def list_bad_clips(conn, ledger_id):
    return conn.execute(
        """SELECT b.id, b.observation_id, p.observation_ref, b.field_name, b.note, b.created_at,
        u.username AS registered_by
        FROM bad_clips b JOIN users u ON u.id=b.registered_by
        LEFT JOIN partial_observations p ON p.id=b.observation_id
        WHERE b.ledger_id=%s ORDER BY b.created_at, b.id""",
        (ledger_id,),
    ).fetchall()


def add_signing(conn, ledger_id, observation_id, label, readings, basis, actor):
    return conn.execute(
        """INSERT INTO handoff_signings(id,ledger_id,observation_id,predicted_label,readings,basis,signed_by)
        VALUES (%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (observation_id) DO NOTHING RETURNING id""",
        (uuid4(), ledger_id, observation_id, label, Jsonb(readings), Jsonb(basis), actor),
    ).fetchone()


def get_signing_for_observation(conn, observation_id):
    return conn.execute(
        "SELECT * FROM handoff_signings WHERE observation_id=%s", (observation_id,),
    ).fetchone()


def list_signings(conn, ledger_id):
    return conn.execute(
        """SELECT s.id, s.observation_id, p.observation_ref, s.predicted_label, s.readings,
        s.basis, s.created_at, u.username AS signed_by
        FROM handoff_signings s JOIN users u ON u.id=s.signed_by
        JOIN partial_observations p ON p.id=s.observation_id
        WHERE s.ledger_id=%s ORDER BY s.created_at, s.id""",
        (ledger_id,),
    ).fetchall()
