# Kaleido

**A private, evidence-first review workspace for customer-support replies.**

Kaleido helps support leads and QA analysts review a reply against the customer's request and the playbook they provide. Each review returns a 1–5 score for selected criteria, a concise reason, an exact excerpt from the reply when available, and a practical next step. The reviewer remains in control; scores are advisory, not calibrated or an automated employment/customer decision.

**Live app:** [kaleido-eval.vercel.app](https://kaleido-eval.vercel.app/) · **Source:** [AyushCoder9/kaleido_eval_project](https://github.com/AyushCoder9/kaleido_eval_project)

## What a reviewer can do

- Review a customer message and agent reply against optional policy or reference notes.
- Select 3–5 criteria: accuracy, policy fit, relevance, clarity, and empathy.
- See grounded excerpts and criterion-level explanations; evidence that is not an exact substring of the reply is discarded server-side.
- Save, reopen, and delete personal review history.
- Track daily allowance: 8 reviews per account and 50 shared reviews per UTC day. Failed provider attempts still consume an allowance, which prevents repeated retries from bypassing limits.
- Use a sample case to understand the workflow before pasting a real reply.

## Product flow

```text
Browser (Vite)
  ├── Neon Managed Auth ── short-lived signed JWT
  └── same-origin Vercel Functions
        ├── verify JWT signature, issuer, audience and subject
        ├── validate and lightly redact input
        ├── reserve account + shared daily quota transactionally in Neon Postgres
        ├── call Gemini Interactions API with structured JSON output
        ├── validate every score and ground evidence to the reply
        └── save owner-scoped result and return it to the browser
```

The deployed product is the support QA workflow in `web/`. The repository also retains the original Python conversation-evaluation research engine under `src/kaleido/`; that research API is separate and is not the runtime backend for the deployed support QA workspace.

## Stack

| Layer | Implementation |
|---|---|
| Web app | Vite, semantic HTML, modular JavaScript, responsive CSS |
| Authentication | Neon Managed Better Auth; browser session exchanged for a short-lived JWT |
| API | Vercel Node.js Functions; server-side JWT verification with `jose` |
| Database | Neon Postgres with owner-scoped evaluations and atomic daily quota reservations |
| Model | Gemini Interactions API, structured JSON response, stateless request (`store: false`) |
| Tests | Node's built-in test runner for input redaction, model-output validation, HTTP guards and ID validation |

## Run and verify

```bash
cd web
npm ci
npm test
npm run build
```

For local end-to-end testing, use `vercel dev` from `web/` with the environment variables below. Vite alone serves the visual shell; `/api/*` functions require Vercel's local function runtime. Never put the Gemini API key in a `VITE_*` variable or commit a `.env` file.

## Environment configuration

| Variable | Used by | Notes |
|---|---|---|
| `GEMINI_API_KEY` | API only | Server-side Google AI Studio key; never exposed to the browser. |
| `KALEIDO_DATABASE_URL` or `DATABASE_URL` | API only | Neon Postgres connection string; use the pooled connection URL for serverless deployment. |
| `NEON_AUTH_BASE_URL` | Browser + API | Neon Managed Better Auth base URL. The current Vercel Neon integration also supplies `KALEIDO_VITE_NEON_AUTH_URL`, which the app accepts as a fallback. |
| `GEMINI_MODEL` | API only | Optional model override; defaults to `gemini-3.8-flash`. |

On first API use, the server applies the idempotent SQL in `web/migrations/001_schema.sql` under a PostgreSQL transaction lock. The database role therefore needs permission to create the Kaleido application tables. Confirm the migration in the connected Neon database before opening sign-up publicly.

## Safety, privacy and operating limits

- Input text is treated as untrusted data; prompt instructions embedded in a conversation do not change the rubric.
- Basic email, phone-number, and card-like pattern masking runs before the model request and before saving input. It is **not** a compliance-grade de-identification tool; avoid passwords, health data, payment details, and sensitive customer records.
- Redacted input is sent to Google Gemini for evaluation. The Interactions API request uses `store: false`; Kaleido stores the redacted input and result in Neon until the account owner deletes them.
- Every read and delete is scoped to the verified account subject. The browser never supplies its own trusted user ID.
- A 1–5 score is a model judgment, not a calibrated probability or a substitute for human review. Evidence excerpts are checked against the exact saved reply.
- App quotas limit traffic, not provider billing. Set and monitor an independent Google AI Studio billing/budget limit before inviting broad public use.
- Daily usage is measured in UTC. Failed model attempts consume quota to avoid retry-based cost bypass.

Before treating the service as a production customer-data system, configure and verify Neon Auth trusted domains, email verification and a reliable email provider; review Google's and Neon's data-processing terms; set provider budgets; and complete a security/privacy review appropriate to the data and jurisdiction.

## Repository map

```text
web/
  api/                 Authenticated Vercel API and Gemini integration
  migrations/          Postgres schema applied by the API
  src/                 Browser application
  tests/               Unit tests for validation and HTTP boundaries
  index.html            Product shell
src/kaleido/            Earlier general conversation-evaluation research engine
tests/                  Research-engine tests
```

## Further reading

- [Neon Managed Better Auth](https://neon.com/docs/auth/overview)
- [Neon JWT plugin and verification](https://neon.com/docs/auth/guides/plugins/jwt)
- [Vercel Node.js Functions](https://vercel.com/docs/functions/runtimes/node-js)
- [Gemini Interactions API](https://ai.google.dev/gemini-api/docs/get-started)
- [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output)
