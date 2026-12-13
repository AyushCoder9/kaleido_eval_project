-- Kaleido product schema. Apply only with a migration role, not the runtime role.
-- The server must derive owner_id from a verified authentication session.
CREATE TABLE IF NOT EXISTS kaleido_accounts (
    owner_id text PRIMARY KEY,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS kaleido_evaluations (
    id uuid PRIMARY KEY,
    owner_id text NOT NULL REFERENCES kaleido_accounts(owner_id),
    created_at timestamptz NOT NULL DEFAULT now(),
    status text NOT NULL CHECK (status IN ('pending', 'completed', 'failed')),
    input jsonb NOT NULL,
    result jsonb,
    error_code text,
    CHECK ((status = 'completed') = (result IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS kaleido_evaluations_owner_created
    ON kaleido_evaluations(owner_id, created_at DESC, id DESC);

-- Counters are reserved before inference and remain charged for failures. This
-- prevents retries or upstream failures from bypassing the budget.
CREATE TABLE IF NOT EXISTS kaleido_usage_daily (
    owner_id text NOT NULL REFERENCES kaleido_accounts(owner_id),
    day date NOT NULL,
    used integer NOT NULL DEFAULT 0 CHECK (used >= 0),
    PRIMARY KEY (owner_id, day)
);
CREATE TABLE IF NOT EXISTS kaleido_global_usage_daily (
    day date PRIMARY KEY,
    used integer NOT NULL DEFAULT 0 CHECK (used >= 0)
);

-- Lock global first, then user, in a transaction. Under READ COMMITTED, the
-- conditional upserts serialize reservations and cannot exceed the limits.
-- Both changes must roll back if either returns no row. This schema alone does
-- not enforce quotas: every call site must follow this transaction protocol.
