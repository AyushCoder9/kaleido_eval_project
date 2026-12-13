# Kaleido product foundation (not deployed)

`001_schema.sql` is an initial database schema, not a production migration. It has not yet been applied or tested against PostgreSQL. The current public application remains a static example explorer. `evaluator.py` contains a bounded Gemini client with mock-tested response validation; it has not been integrated with an authenticated API or tested against the real provider.

Required before release:
- Verify Neon Auth sessions server-side; never accept a user ID supplied by the client. Establish CSRF and origin protections for cookie-authenticated writes.
- Reserve both global and per-user daily inference allowances atomically in one database transaction before invoking Gemini. Handle retries and abuse, and cap request size and provider tokens. Configure an actual provider spending limit separately.
- Scope every read, update and delete to the verified owner. Test cross-account access and deletion.
- Validate and ground structured model outputs; do not describe model estimates as calibrated without a held-out calibration study. Treat conversation content as untrusted prompt input.
- Define data retention, account deletion, consent, privacy policy and error handling. Do not log conversation text or secrets.
- Test migrations, quota races, auth failures, Gemini failures, the browser workflow and deployed behavior before enabling public usage.
