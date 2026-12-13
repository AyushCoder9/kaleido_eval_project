CREATE TABLE IF NOT EXISTS kaleido_schema_migrations (
  version integer PRIMARY KEY,
  applied_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS kaleido_accounts (
  owner_id text PRIMARY KEY,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS kaleido_evaluations (
  id uuid PRIMARY KEY,
  owner_id text NOT NULL REFERENCES kaleido_accounts(owner_id) ON DELETE CASCADE,
  idempotency_key uuid NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  status text NOT NULL CHECK (status IN ('pending', 'completed', 'failed')),
  input jsonb NOT NULL,
  result jsonb,
  error_code text,
  UNIQUE (owner_id, idempotency_key),
  CHECK ((status = 'completed') = (result IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS kaleido_evaluations_owner_created
  ON kaleido_evaluations(owner_id, created_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS kaleido_usage_daily (
  owner_id text NOT NULL REFERENCES kaleido_accounts(owner_id) ON DELETE CASCADE,
  day date NOT NULL,
  used integer NOT NULL DEFAULT 0 CHECK (used >= 0),
  PRIMARY KEY (owner_id, day)
);

CREATE TABLE IF NOT EXISTS kaleido_global_usage_daily (
  day date PRIMARY KEY,
  used integer NOT NULL DEFAULT 0 CHECK (used >= 0)
);
