-- Robust partial-video annotation ledger on top of an approved ReliefF run.
-- All time accounting is stored in annotation minutes. Roles reuse the
-- existing accounts: analyst drives the ledger, reviewer signs verdicts.

CREATE TABLE annotation_ledgers (
    id uuid PRIMARY KEY,
    run_id uuid NOT NULL UNIQUE REFERENCES runs(id),
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    capacity_minutes integer NOT NULL CHECK (capacity_minutes BETWEEN 0 AND 2500),
    reserved_minutes integer NOT NULL DEFAULT 0 CHECK (reserved_minutes >= 0),
    settled_minutes integer NOT NULL DEFAULT 0 CHECK (settled_minutes >= 0),
    approved_fields jsonb NOT NULL CHECK (jsonb_typeof(approved_fields) = 'array'),
    train_points jsonb NOT NULL CHECK (jsonb_typeof(train_points) = 'array'),
    train_labels jsonb NOT NULL CHECK (jsonb_typeof(train_labels) = 'array'),
    scaling jsonb NOT NULL CHECK (jsonb_typeof(scaling) = 'object'),
    pattern_report jsonb NOT NULL CHECK (jsonb_typeof(pattern_report) = 'object'),
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    CHECK (reserved_minutes + settled_minutes <= capacity_minutes)
);

CREATE TABLE partial_observations (
    id uuid PRIMARY KEY,
    ledger_id uuid NOT NULL REFERENCES annotation_ledgers(id) ON DELETE CASCADE,
    observation_ref text NOT NULL,
    squad text NOT NULL,
    readings jsonb NOT NULL CHECK (jsonb_typeof(readings) = 'object'),
    created_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (ledger_id, observation_ref)
);

CREATE TABLE annotation_tasks (
    id uuid PRIMARY KEY,
    ledger_id uuid NOT NULL REFERENCES annotation_ledgers(id) ON DELETE CASCADE,
    observation_id uuid NOT NULL REFERENCES partial_observations(id) ON DELETE CASCADE,
    field_name text NOT NULL,
    duration_minutes integer NOT NULL CHECK (duration_minutes > 0),
    state text NOT NULL DEFAULT 'pending'
        CHECK (state IN ('pending','claimed','completed','void','bad_pending')),
    actual_minutes integer CHECK (actual_minutes IS NULL OR (actual_minutes >= 0 AND actual_minutes <= duration_minutes)),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (observation_id, field_name)
);

CREATE TABLE task_claims (
    id uuid PRIMARY KEY,
    task_id uuid NOT NULL REFERENCES annotation_tasks(id) ON DELETE CASCADE,
    claim_key text NOT NULL UNIQUE,
    claimed_by uuid NOT NULL REFERENCES users(id),
    reserved_minutes integer NOT NULL CHECK (reserved_minutes > 0),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE bad_clips (
    id uuid PRIMARY KEY,
    ledger_id uuid NOT NULL REFERENCES annotation_ledgers(id) ON DELETE CASCADE,
    observation_id uuid REFERENCES partial_observations(id) ON DELETE CASCADE,
    field_name text,
    note text NOT NULL CHECK (char_length(note) BETWEEN 4 AND 600),
    registered_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE ledger_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ledger_id uuid NOT NULL REFERENCES annotation_ledgers(id) ON DELETE CASCADE,
    actor_id uuid REFERENCES users(id),
    action text NOT NULL,
    target text NOT NULL,
    details jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE pattern_validations (
    id uuid PRIMARY KEY,
    ledger_id uuid NOT NULL REFERENCES annotation_ledgers(id) ON DELETE CASCADE,
    missing_pattern jsonb NOT NULL CHECK (jsonb_typeof(missing_pattern) = 'array'),
    holdout_squads jsonb NOT NULL CHECK (jsonb_typeof(holdout_squads) = 'array'),
    balanced_accuracy double precision NOT NULL,
    adopted boolean NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE handoff_signings (
    id uuid PRIMARY KEY,
    ledger_id uuid NOT NULL REFERENCES annotation_ledgers(id),
    observation_id uuid NOT NULL REFERENCES partial_observations(id),
    predicted_label text NOT NULL,
    readings jsonb NOT NULL CHECK (jsonb_typeof(readings) = 'object'),
    basis jsonb NOT NULL CHECK (jsonb_typeof(basis) = 'object'),
    signed_by uuid NOT NULL REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (observation_id)
);

CREATE INDEX tasks_ledger_state ON annotation_tasks (ledger_id, state, id);
CREATE INDEX partials_ledger ON partial_observations (ledger_id, id);
CREATE INDEX claims_task ON task_claims (task_id);
CREATE INDEX ledger_events_order ON ledger_events (ledger_id, id);
CREATE INDEX signings_run ON handoff_signings (ledger_id, created_at DESC);
