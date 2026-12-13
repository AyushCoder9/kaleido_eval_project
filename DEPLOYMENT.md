# Deploy the Kaleido support QA workspace

The current web product lives in `web/` and deploys as a Vite app plus Vercel Node.js Functions. The Python research engine described in the archived planning documents is a separate application and is not part of this Vercel deployment.

## Vercel project settings

- **Root Directory:** `web`
- **Framework:** Vite
- **Build command:** `npm run build`
- **Output directory:** `dist`
- **Node.js:** 20 or newer (CI verifies with Node 22)
- **Functions:** `web/api/*.js`; configured with a 30-second maximum duration and the SQL migration included in the function bundle.

The app is intended to publish at [https://kaleido-eval.vercel.app](https://kaleido-eval.vercel.app). Deploy from the Git-connected Vercel project after the branch checks pass; do not use the old Streamlit deployment URL in the historical plan.

## Required server-side variables

Configure these for the Vercel environments that should accept reviews:

| Variable | Requirement |
|---|---|
| `GEMINI_API_KEY` | Secret; server-side only. The frontend never receives it. |
| `KALEIDO_DATABASE_URL` | Neon Postgres pooled connection string; may be named `DATABASE_URL` if the integration provides that instead. |
| `KALEIDO_VITE_NEON_AUTH_URL` | Non-secret Neon Managed Better Auth base URL. The API and browser both use this existing integration variable. `NEON_AUTH_BASE_URL` is also accepted. |
| `GEMINI_MODEL` | Optional; defaults to `gemini-3.8-flash`. |

Never use `VITE_GEMINI_API_KEY`, commit `.env` files, or put any database credential in a browser-visible variable.

## Neon setup

1. Connect the intended Neon Postgres database to the Vercel project and confirm the pooled connection string is available in the production environment.
2. Enable Managed Better Auth on the matching Neon branch and configure the production app origin as a trusted domain.
3. For a public sign-up flow, configure email verification and a reliable sender. Disable localhost access on the production branch; keep it enabled only on a separate development branch if required.
4. The first authenticated API request applies `web/migrations/001_schema.sql` in a transaction protected by a PostgreSQL advisory lock. The runtime DB role needs `CREATE` permission in the target schema. Verify the resulting `kaleido_*` tables and the `kaleido_schema_migrations` row after deployment.

## Gemini setup

1. Add the user's Google AI Studio key as the Vercel server-only `GEMINI_API_KEY` production secret.
2. Keep the default model unless the key's project has a different approved model available; an override can be set through `GEMINI_MODEL`.
3. Set an independent provider billing alert or spending limit in Google AI Studio. Kaleido's 8-per-user and 50-shared daily quotas are traffic guards, **not a provider billing cap**.
4. Gemini requests use the Interactions API with a bounded output, a structured schema, and `store: false`. Kaleido saves the redacted input and validated output in Neon until the user deletes the review.

## Release and smoke-test checklist

```bash
cd web
npm ci
npm run verify
```

After a Vercel deployment:

1. Check `GET /api/health`; it should report database, auth, and evaluator ready without exposing secrets.
2. Confirm the deployed sign-up/sign-in flow from the exact production domain. Confirm verification email delivery if enabled.
3. Run one synthetic, non-sensitive sample evaluation and confirm the actual returned model, validated scores, grounded evidence, history persistence, and delete action.
4. Confirm unauthenticated API calls fail, a second account cannot access or delete the first account's review, and the usage endpoint reports the remaining daily quota.
5. Exercise user and shared quota boundaries in a non-production test environment. A failed Gemini call remains charged by design.
6. Inspect Vercel function logs for configuration/latency issues; logs must not contain prompts, response text, JWTs, or API keys.
7. Confirm the public privacy notice, trusted domains, email verification, data-retention behavior, and provider billing budget before inviting real support teams.

Do not use live customer records until the company has completed the privacy, security, legal, and data-processing review required for its jurisdiction and contracts. Basic pattern masking is not a compliance-grade de-identification system.

## Older Python engine

The original facet-based conversation-evaluation service can still be run locally from the project root with its Python environment and Docker Compose files. Its `KALEIDO_BACKEND=stub` / vLLM deployment notes are not instructions for deploying the support QA workspace. See `TECHNICAL_PLAN.md` and `AGENTIC_IDE_PROMPT.md` for that engine's historical design.
