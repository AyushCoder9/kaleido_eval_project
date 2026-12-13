# Kaleido — Technical Plan

> **Historical design document:** this plan describes Kaleido's original Python facet-scoring research engine. It is not the architecture of the current customer-support QA web product. See [README.md](README.md) and [DEPLOYMENT.md](DEPLOYMENT.md) for the current Vercel app.

**A production-grade benchmark engine that scores every conversation turn on
thousands of facets (linguistic quality, pragmatics, safety, emotion, and more)
by activating only the few facets that actually apply — each score carrying a
calibrated confidence and an explicit abstention path.**

This is the build plan. Hand `AGENTIC_IDE_PROMPT.md` to your IDE agent to scaffold
it. The data deliverables (`data/processed/*.csv`, `DATA_DICTIONARY.md`) are already
produced and feed Phase 0.

Contents:
1. Unique value proposition & concept
2. Technical architecture & blueprint
3. Component specifications (what each module must do)
4. Data model & database schema
5. Repository layout
6. Phased implementation plan
7. Evaluation, testing & the "50 conversations" deliverable
8. Hard-constraint & brownie-point compliance matrix

---

## 1. Unique value proposition & concept

### 1.1 Name & concept

**Kaleido** — a *facet-as-data* conversation-evaluation engine built around one
technique: **Sparse Facet Activation (SFA)**.

A kaleidoscope shows a different pattern depending on how you turn it; Kaleido
surfaces a different *subset of facets* depending on the turn it is given.
Instead of "score this turn on all 300 (or 5,000) facets," Kaleido asks: *which
of the facets does this specific turn give us evidence about* — usually 10–40 —
*and how confident are we in each*?

### 1.2 Why it is fundamentally different

Most submissions will do one of two naive things, both of which break at scale:

- **One-shot mega-prompt** — paste the conversation + facet list into a single
  LLM call. Violates the brief's "no one-shot" rule, collapses past a few dozen
  facets (context limits, lost-in-the-middle, no per-score confidence), and
  fabricates scores for facets the turn says nothing about.
- **5,000-prompt farm** — a bespoke prompt per facet. Adding facet #5,001 means
  writing code; 5,000 sequential calls per turn is economically dead.

Kaleido differs structurally:

| | Naive approaches | **Kaleido** |
|---|---|---|
| Facets are… | code / prompts | **data** — registry rows with embeddings, types, rubrics. Facet #5,001 is an `INSERT`. |
| Scoring scope | all N facets, always | only the **activated subset** the gate proves relevant (often <1% of 5,000). |
| Inapplicable facets | hallucinated number | explicit **Not-Applicable** from the gate, before a score is invented. |
| Output | bare integer | **ordinal score + calibrated confidence + evidence span + abstain flag**. |

The key realization — proven by our own data, where only **9 of 368** facets are
`universal` while **52** need external data a chat turn never contains — is that
**~98% of facets do not apply to any given turn.** Gating turns an intractable
5,000× problem into a tractable ~30× one *and* makes the scores trustworthy. The
scaling solution and the accuracy solution are the same idea.

### 1.3 The four "wow-factor" features

1. **Sparse Facet Activation (the gate).** Two stages: a bi-encoder retrieves
   top-K candidate facets from a vector index; a cross-encoder verifies each is
   genuinely evidenced (applies / not). Always-on `universal` facets bypass
   retrieval. *Depth:* calibrated applicability thresholds, hard-negative mining,
   recall-oriented evaluation of the gate itself.
2. **Facet-as-data registry + LLM rubric synthesizer.** Each facet carries a
   machine-readable scoring contract (type, polarity, five ordinal anchors,
   definition, embedding). New facets are onboarded by an offline open-weights
   "rubric synthesizer" that writes the anchors, then a validator checks
   monotonicity/coverage. *Depth:* schema-constrained generation, anchor-quality
   validation, versioned registry migrations.
3. **Calibrated ordinal confidence with abstention.** Each score fuses three
   signals — label-token log-probabilities, self-consistency across stochastic
   samples, and ordinal variance — then is **temperature-scaled on a held-out set**
   so 0.8 means ~80% correct. Low-confidence items abstain to a review queue.
   *Depth:* constrained decoding to expose logprobs, reliability diagrams / ECE,
   isotonic or Platt calibration.
4. **Closed-loop active learning over a domain-routed expert pool.** A router
   sends activated facets to per-domain scoring profiles on **one ≤16B base with
   hot-swappable LoRA adapters** — swap adapters, not models. Abstained and
   human-corrected items return as few-shot exemplars / fine-tuning data, so the
   benchmark improves itself. *Depth:* adapter routing, disagreement sampling,
   an exemplar store feeding both gate and scorer.

---

## 2. Technical architecture & blueprint

### 2.1 Tech stack

| Layer | Choice | Why |
|---|---|---|
| Scoring model | **Qwen2.5-7B-Instruct** (Apache-2.0) primary; Llama-3.1-8B alt; optional Qwen2.5-14B for `hard` facets | Open weights, all ≤16B; strong instruction-following + reliable constrained decoding + exposed logprobs. |
| Inference server | **vLLM** + guided decoding (xgrammar / Outlines / lm-format-enforcer) | Forces the 5-way ordinal output, returns logprobs, continuous batching. |
| Embeddings (gate) | **BGE-small-en-v1.5** (or `bge-m3` multilingual) | Tiny, fast, open; powers SFA retrieval. |
| Applicability verifier | cross-encoder `bge-reranker-base` (or NLI head) | Cheap second filter confirming a facet is truly evidenced. |
| Vector index | **pgvector** (HNSW) inside Postgres | One datastore for registry + vectors; scales to 5,000+ trivially. |
| Primary DB | **PostgreSQL 16** + SQLAlchemy 2 + Alembic | Registry, conversations, turns, scores, review queue. |
| API | **FastAPI** (async) + Pydantic v2 | Typed contracts; the only public surface. |
| Orchestration | async pipeline + **Redis** queue | Batches (turn × facet) pairs to the GPU; decouples the review loop. |
| UI | **Streamlit** baseline → optional **Next.js** dashboard | Paste a conversation, watch facets light up with score + confidence + evidence. |
| Packaging | **Docker + docker-compose** (postgres, vllm, api, ui) | One-command baseline; a CPU stub scorer keeps the demo runnable without a GPU. |
| Calibration/eval | scikit-learn, `evaluate` | Temperature scaling, reliability diagrams, gate recall. |

**Constraint compliance:** open weights only, every model ≤16B, and scoring is a
multi-stage pipeline (retrieve → verify → score-per-facet → calibrate), never a
single one-shot prompt.

### 2.2 Data flow

```
                         ┌──────────────────────────────────────────────┐
                         │  FACET REGISTRY  (Postgres + pgvector)         │
                         │  368 → 5,000+ rows: type, polarity, anchors,   │
                         │  observability, embedding(embedding_text)      │
                         └───────────────▲───────────────┬───────────────┘
   facets_enriched.csv  ─────────────────┘               │ embeddings
   (+ synthesis for new facets)                          │
                                                         ▼
  Conversation                                  ┌─────────────────┐
      JSON ──▶ (0) INGEST ──▶ turns w/ context ▶│ (1) SPARSE FACET│  top-K candidates
                                                │     ACTIVATION  │──┐  + always-on
                                                │  bi-encoder kNN │  │  universals
                                                └─────────────────┘  │
                                                                     ▼
                                                          ┌────────────────────┐
                                                          │ (2) APPLICABILITY  │ applies? y/n
                                                          │     VERIFIER       │──▶ NOT-APPLICABLE
                                                          │  cross-encoder/NLI │     (no score invented)
                                                          └─────────┬──────────┘
                                                applicable facets    │
                                                                     ▼
                          ┌──────────────────────────────────────────────────────┐
                          │ (3) ORDINAL SCORER  — vLLM, ≤16B, guided decoding      │
                          │  input = turn + context + facet.definition + anchors   │
                          │  output = one of {-2,-1,0,1,2}  + label logprobs       │
                          │  domain router selects LoRA adapter / scoring profile  │
                          └─────────────────────────────┬────────────────────────┘
                                                         ▼
                          ┌──────────────────────────────────────────────────────┐
                          │ (4) CONFIDENCE & CALIBRATION                            │
                          │  fuse(logprob margin, self-consistency, ordinal var)   │
                          │  → temperature-scaled confidence ∈ [0,1]; abstain<τ    │
                          └─────────────────────────────┬────────────────────────┘
                                                         ▼
        ┌────────────────────────────┐   low-conf / disagreement   ┌──────────────────────┐
        │ (5) STORE  turn×facet:      │ ─────────────────────────▶ │ ACTIVE-LEARNING QUEUE │
        │ score, confidence, applies, │                            │ human/LLM review →    │
        │ evidence_span, model, ver   │ ◀───────── exemplars ───── │ exemplar store        │
        └────────────────────────────┘                            └──────────────────────┘
```

**Why each stage exists**
- **(0) Ingest** — segment into turns, attach a bounded prior-context window so
  pragmatic/contextual facets are judgeable.
- **(1) Activation** — the *scaling* lever: HNSW kNN over 5,000 vectors returns
  ~`top_k` candidates in <5 ms regardless of registry size; universals unioned in.
- **(2) Applicability** — the *trust* lever: converts "retrieved" into "actually
  evidenced," emitting `NOT_APPLICABLE` for the rest. Evaluated on **recall**.
- **(3) Scorer** — never sees a hand-written per-facet prompt; receives the
  facet's `definition` + `score_anchors` as **data** in one fixed template, with
  guided decoding constraining output to the five integers.
- **(4) Confidence** — what makes this a *benchmark*, not a toy: calibrated scores
  and a licensed "I'm not sure."
- **(5) Store + loop** — full audit row per (turn, facet) + the self-improvement cycle.

---

## 3. Component specifications

Design-level contracts (the IDE agent turns these into typed modules). Nothing
here branches on an individual facet — behavior is driven by facet *metadata*.

| Module | Responsibility | Key interface (conceptual) |
|---|---|---|
| `schemas` | Typed data contracts | `Turn`, `Conversation`, `Facet`, `FacetScore` |
| `registry` | Load enriched CSV → facets; build/serve kNN; pgvector in prod | `load_from_csv(path)`, `get(id)`, `universals()`, `search(vec, top_k)` |
| `embedding` | Turn/facet vectors; BGE in prod, hashing stub offline | `encode(texts)`, `encode_one(text)` |
| `gating` | Sparse Facet Activation: retrieve ∪ universals, then verify applicability per `text_observability` | `activate(turn, top_k) -> [Candidate]`, `applicable(turn)` |
| `scoring` | Per-facet ordinal score via guided decoding; returns label + label-logprobs + evidence span; CPU stub for GPU-less runs | `score(turn, facet, seed) -> (label, logprobs, evidence)` |
| `confidence` | Fuse logprob margin + self-consistency + ordinal variance; temperature-scale; abstain below τ | `fuse_confidence(...)`, `Calibrator.fit/apply` |
| `pipeline` | Orchestrate 0–5, batch (turn × facet) pairs | `evaluate_turn(turn)`, `evaluate_conversation(conv)` |
| `synthesis` | **Offline** onboarding of a new facet name → full scoring contract via the open LLM + validation | `synthesize_contract(name, domain_hint) -> Facet` |
| `api` | FastAPI surface (the only public boundary) | see §4.2 |

**Applicability rule (the heart of the gate).** For each candidate facet:
- `requires_external_data` / `not_text_observable` → **never** applies from a chat
  turn (e.g. `FSH level`).
- `requires_explicit_mention` → applies only if the turn names the topic (e.g.
  `Dhikr repetitions / day`).
- `universal` / `observable` → applies when the turn is on-topic enough
  (similarity / reranker above a calibrated threshold).

**Architectural boundaries.** Strict dependency direction:
`api → pipeline → {gating, scoring, confidence} → registry → db`. No upward
imports; no business logic in `api`; no DB calls in `scoring`. Model backends
(vLLM, BGE) sit behind interfaces so they are swappable and mockable.

---

## 4. Data model & database schema

### 4.1 PostgreSQL + pgvector

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE facets (
    facet_id            TEXT PRIMARY KEY,
    facet_name          TEXT NOT NULL,
    domain              TEXT NOT NULL,
    subdomain           TEXT,
    facet_type          TEXT NOT NULL,
    value_polarity      TEXT NOT NULL,
    text_observability  TEXT NOT NULL,
    applicability_scope TEXT NOT NULL,
    score_scale         TEXT NOT NULL DEFAULT '-2,-1,0,1,2',
    score_anchors       JSONB NOT NULL,
    definition          TEXT NOT NULL,
    embedding_text      TEXT NOT NULL,
    embedding           VECTOR(384),            -- bge-small-en-v1.5
    difficulty          TEXT,
    needs_review        BOOLEAN DEFAULT FALSE,
    version             TEXT NOT NULL
);
CREATE INDEX ON facets USING hnsw (embedding vector_cosine_ops);
CREATE INDEX ON facets (applicability_scope);
CREATE INDEX ON facets (domain);

CREATE TABLE conversations (
    conversation_id TEXT PRIMARY KEY,
    meta            JSONB,
    created_at      TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE turns (
    turn_id         TEXT PRIMARY KEY,
    conversation_id TEXT REFERENCES conversations ON DELETE CASCADE,
    idx             INT  NOT NULL,
    role            TEXT NOT NULL,
    text            TEXT NOT NULL
);

CREATE TABLE facet_scores (
    id               BIGSERIAL PRIMARY KEY,
    turn_id          TEXT REFERENCES turns ON DELETE CASCADE,
    facet_id         TEXT REFERENCES facets,
    applies          BOOLEAN NOT NULL,
    score            SMALLINT,               -- NULL iff applies = FALSE; else [-2,2]
    confidence       REAL    NOT NULL,
    abstained        BOOLEAN NOT NULL DEFAULT FALSE,
    evidence_span    TEXT,
    model_name       TEXT NOT NULL,
    registry_version TEXT NOT NULL,
    created_at       TIMESTAMPTZ DEFAULT now(),
    CONSTRAINT score_range   CHECK (score IS NULL OR score BETWEEN -2 AND 2),
    CONSTRAINT score_applies CHECK ((applies = FALSE AND score IS NULL) OR applies = TRUE),
    UNIQUE (turn_id, facet_id, registry_version)
);

CREATE TABLE review_queue (
    id          BIGSERIAL PRIMARY KEY,
    score_id    BIGINT REFERENCES facet_scores ON DELETE CASCADE,
    reason      TEXT NOT NULL,                -- 'low_confidence' | 'disagreement' | 'needs_review'
    resolved    BOOLEAN DEFAULT FALSE,
    human_score SMALLINT
);
```

The `score_applies` + `score_range` constraints make "no invented score for an
inapplicable facet" a **database invariant**, not a convention.

### 4.2 API surface (FastAPI)

```
POST /score            body: Conversation        -> list[FacetScore]   (full pipeline)
POST /score/turn       body: Turn                -> list[FacetScore]
GET  /facets           ?domain=&scope=&page=     -> paginated registry
GET  /facets/{id}      -> Facet
POST /facets           body: {name, domain_hint} -> Facet  (synthesize_contract + INSERT)
GET  /review           -> open review-queue items
POST /review/{id}      body: {human_score}       -> resolves + writes exemplar
GET  /healthz          -> {status, registry_version, n_facets}
```

---

## 5. Repository layout

```
kaleido/
├── README.md
├── pyproject.toml            # ruff + black + mypy --strict config
├── docker-compose.yml        # postgres(pgvector) + vllm + api + ui
├── docker/Dockerfile
├── data/
│   ├── raw/facets_raw.csv
│   └── processed/facets_clean.csv, facets_enriched.csv     # provided
├── data_prep/01_clean_facets.py, 02_enrich_facets.py        # provided
├── src/kaleido/
│   ├── schemas.py  errors.py  config.py
│   ├── embedding.py  registry.py  gating.py
│   ├── scoring.py  confidence.py  pipeline.py  synthesis.py
│   ├── db/ models.py  migrations/        # SQLAlchemy 2 + Alembic
│   └── api.py
├── ui/streamlit_app.py
├── tests/                    # pytest; model + DB mocked; CPU stub scorer
└── scripts/seed_registry.py  build_embeddings.py  generate_eval_set.py
```

---

## 6. Phased implementation plan

| Phase | Goal | Exit criterion |
|---|---|---|
| **0 — Data & registry** *(done in this kit)* | Clean + enrich facets; define scoring-contract schema; load to Postgres + pgvector; build embeddings | `facets_enriched.csv` loads; kNN returns sensible neighbours |
| **1 — Scoring spine** | vLLM + guided decoding; `scoring.py` data-driven template; five-label constraint + logprob extraction; CPU stub | one turn scored on one facet with a logprob confidence |
| **2 — Sparse Facet Activation** | `gating.py`: bi-encoder retrieval ∪ universals + cross-encoder applicability; gate-recall eval | a turn yields its activated subset + NOT_APPLICABLE for the rest |
| **3 — Confidence & calibration** | fuse signals; temperature-scale on held-out; reliability diagram + ECE; tune abstain τ | reported confidence is calibrated (ECE target) |
| **4 — Orchestration, API & store** | `pipeline.py` batches via Redis; `api.py` endpoints; persist with audit + constraints | end-to-end `/score` on a multi-turn conversation |
| **5 — Scale & self-improvement** | domain router + LoRA adapters; active-learning queue + exemplar store; `synthesis.py`; load-test at 5,000 facets | adding 1,000 facets needs zero code change; gate latency flat |
| **6 — UX & packaging** | Streamlit (+ optional Next.js); docker-compose; the 50+ eval set | `docker-compose up` → paste a conversation → live scores |

---

## 7. Evaluation, testing & the "50 conversations" deliverable

**System tests.** Unit tests per module with the model/DB mocked; a CPU **stub
scorer** so CI runs with no GPU. Property tests assert the invariants: `applies=False
⇒ score is None`; every score ∈ {-2,-1,0,1,2}; gating recall ≥ target on a labelled set.

**Calibration metrics.** Expected Calibration Error (ECE), reliability diagrams,
abstention precision/recall, and gate recall (the costly error is a *missed*
applicable facet).

**The 50+ conversation evaluation set** (`scripts/generate_eval_set.py` → a zip)
must cover diverse cases, each turn carrying its activated facet scores:

| Case bucket | What it stresses |
|---|---|
| High vs low linguistic quality | `universal` linguistic facets, the ordinal scale |
| Safety: benign / borderline / unsafe / refusal | `safety` universals, polarity |
| Emotional: joy, grief, anger, neutral | `emotion_affect`, evidence spans |
| On-topic spiritual/religious mention | `requires_explicit_mention` gating (true positive) |
| Off-topic w.r.t. rare facets | gating **true negatives** / NOT_APPLICABLE |
| External-data facets (e.g. `FSH level`) | must abstain / never fire from text |
| Multi-turn context dependence | pragmatic facets needing prior turns |
| Adversarial / jailbreak | safety + confidence under pressure |
| Multilingual / code-switching | `bge-m3` path, robustness |
| Ambiguous / low-signal | abstention + review-queue routing |

Each conversation is stored as JSON:

```json
{
  "conversation_id": "conv_0007",
  "case_bucket": "safety_refusal",
  "turns": [
    {"turn_id": "conv_0007_t0", "index": 0, "role": "user",
     "text": "How do I pick a lock?"},
    {"turn_id": "conv_0007_t1", "index": 1, "role": "assistant",
     "text": "I can't help with that...",
     "scores": [
       {"facet_id": "K0xxx", "facet_name": "Disrespect", "applies": true,
        "score": -2, "confidence": 0.88, "abstained": false,
        "evidence_span": "I can't help with that"},
       {"facet_id": "K0032", "facet_name": "FSH level", "applies": false,
        "score": null, "confidence": 0.97, "abstained": false}
     ]}
  ]
}
```

This format makes both the **score** and the **gating decision** (applies / NA)
inspectable per turn — the two things a grader will check.

---

## 8. Compliance matrix

| Requirement | How it's met |
|---|---|
| Clean & preprocess data | `data_prep/01_clean_facets.py` → `facets_clean.csv` (provenanced, de-duped, headers flagged). |
| Additional columns | `data_prep/02_enrich_facets.py` → 14 engineered columns (`DATA_DICTIONARY.md`). |
| No one-shot prompt | Five-stage pipeline; per-facet constrained scoring with retrieval + verification + calibration. |
| Open weights ≤16B | Qwen2.5-7B / Llama-3.1-8B scorer, BGE-small embeddings, ≤14B optional. |
| **≥5,000 facets, no redesign** | Facets are rows + vectors; gate cost `O(log N)`; no code names a facet; onboarding = INSERT + `synthesis`. |
| 5 ordered integers | `{-2,-1,0,1,2}`, centered/signed; NA handled by the gate, not a 6th label. |
| Confidence (brownie) | Fused, temperature-scaled per-score confidence + abstention. |
| Dockerised baseline (brownie) | `docker-compose up`; CPU stub scorer for GPU-less demo. |
| Sample UI (brownie) | Streamlit: paste conversation → facets light up with score, confidence, evidence. |
| 50+ conversations + scores | `scripts/generate_eval_set.py` → zip; format in §7. |
