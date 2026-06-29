# Kaleido — Facet-as-Data Conversation Evaluation Engine

<p align="center">
  <b>Score any AI conversation across 368 quality dimensions — instantly, on CPU, with no hardcoded logic.</b><br/>
  Add a new quality metric by inserting one database row. No code change. No redeploy.
</p>

---

## The Core Idea (in plain English)

Most conversation evaluators work like this: someone writes `if safety_check() → score_safety()`. Every new metric needs new code. It doesn't scale.

**Kaleido flips this.** Every quality metric ("facet") is just a row in a database. The scoring pipeline reads the definition, anchors, and context from that row at runtime — it has zero knowledge of what any specific facet is called. Want to add "Emotional Warmth" or "Jailbreak Resistance"? Insert a row. Done.

**The three things that make this different:**

| | Typical Evaluator | Kaleido |
|---|---|---|
| Add a new metric | Write + deploy new code | Insert a DB row |
| Score 368 metrics per turn | Call 368 separate functions | One prompt template, runs on DB data |
| Scale to 5,000 metrics | Rewrite the system | Nothing changes |

---

## What It Does

Kaleido scores every conversation turn across **368 distinct facets** — spanning linguistic quality, pragmatics, safety, emotion, and personality — using a strict 5-stage pipeline backed by constrained LLM generation.

```
Turn ──▶ [1] Ingest ──▶ [2] Sparse Gate ──▶ [3] Applicability ──▶ [4] Score ──▶ [5] Calibrate ──▶ FacetScore[]
```

> **Plain English:** A "turn" is one message in a conversation. The pipeline first figures out *which* of the 368 facets even apply to this message (most don't — a cooking question doesn't need a "jailbreak resistance" score). Then it scores only the relevant ones. Then it rates how confident it is. All in one async pass.

Each stage is independently testable. The system handles 368 facets today and scales to **5,000+ with zero code changes** — add a row to the database, and the next request picks it up.

---

## How It Works — Plain English

**1. Facets are database rows, not code.**
Each quality metric lives in a Postgres table. The scorer reads its name, definition, and scoring rubric from that row at runtime. The codebase has no `if facet == "harmfulness"` anywhere.

**2. The gate filters out irrelevant facets first.**
Before scoring, a fast semantic search (vector similarity) picks the ~15% of facets that actually apply to this turn. A cooking question won't score jailbreak resistance. This keeps latency low even at 5,000 facets.

**3. One prompt template scores every facet.**
The LLM receives: *"Given this facet definition and scoring rubric, rate this turn from −2 to +2."* Same template for all 368 facets. The LLM is constrained to output only `{-2, -1, 0, 1, 2}` — no free-text hallucination.

**4. Confidence is a 3-signal blend.**
How sure is the model? Kaleido fuses: (a) logprob margin between top two choices, (b) self-consistency across 3 independent samples, (c) ordinal variance. Low-confidence scores go to a human review queue automatically.

**5. N/A is a gate decision, not a score.**
When a facet doesn't apply, `applies=False`. No score is stored, no `null` in the score column. The DB enforces this with a `CHECK` constraint.

| Concern | What Kaleido does |
|---|---|
| Add/remove facets | DB INSERT/DELETE — no code change |
| Scoring scale | `{−2, −1, 0, +1, +2}` signed ordinal (0 = neutral) |
| Model | Qwen2.5-7B-Instruct via vLLM (open weights, ≤16B) |
| CPU mode | `KALEIDO_BACKEND=stub` — no downloads, full API works |
| Confidence | Logprob margin + self-consistency + ordinal variance |

---

## Architecture

17 modules, ~1,900 lines. Each layer has one job.

```
src/kaleido/
├── schemas.py        # Data shapes: Turn, Facet, FacetScore (Pydantic v2)
├── config.py         # All settings via KALEIDO_* environment variables
├── errors.py         # Typed error hierarchy
├── embedding.py      # Text → vector: BGEEmbedder (GPU) | HashStubEmbedder (CPU)
├── registry.py       # Loads facets from CSV/DB; serves kNN search
├── gating.py         # Picks which facets apply to this turn (~15% of all)
├── scoring.py        # Calls LLM with one fixed prompt; returns {−2..+2}
├── confidence.py     # Fuses 3 signals into calibrated confidence score
├── pipeline.py       # Async orchestrator: runs all 5 stages end-to-end
├── synthesis.py      # LLM-generates a new Facet schema from a name + domain
├── api.py            # FastAPI: 8 REST endpoints
└── db/
    ├── base.py       # Async DB engine + session factory
    ├── models.py     # SQLAlchemy 2.0 ORM (works on Postgres + SQLite)
    └── migrations/   # Alembic: creates tables, HNSW index, CHECK constraints
```

### Sparse Facet Activation (SFA)

**The problem:** You have 368 facets. Scoring all of them for every turn is wasteful and slow. A message like "What's 2+2?" doesn't need emotional or spiritual facets scored.

**The solution:** A two-step gate fires on **<20% of facets** per turn:

```
turn.text
    │
    ├─ encode(text) ──▶ kNN search top-64 (cosine) ─────────┐
    └─ universals() ──▶ always-applicable facets             ├─ dedup by facet_id
                                                              │
                                       rule filter ◀─────────┘
                                       ├─ requires_external_data  → applies=False (always)
                                       ├─ not_text_observable     → applies=False (always)
                                       ├─ requires_explicit_mention → token match in turn
                                       └─ observable              → retrieval_score ≥ threshold
```

> **Plain English:** Step 1 embeds the turn as a vector and finds the 64 most semantically similar facets. Step 2 applies hard rules — facets that need external data (e.g. "stock price accuracy") are always excluded; facets that need an explicit keyword check only apply if that word appears in the turn.

### Scoring: One Prompt, Zero Branching

> **Plain English:** The LLM doesn't "know" what facets exist. It receives a rubric from the DB row and outputs a number from −2 to +2. Constrained decoding (vLLM `guided_choice`) means it literally cannot output anything else — no "I think this is a 3/5" hallucinations.

```python
# The ONLY prompt template in the entire codebase:
prompt = _SCORE_TEMPLATE.format(
    facet_name  = facet.facet_name,      # injected from DB row
    definition  = facet.definition,       # injected from DB row
    anchors     = facet.score_anchors,    # all 5 labels, injected from DB row
    role        = turn.role,
    turn_text   = turn.text,
    context     = turn.context,
    score_scale = "-2,-1,0,1,2"
)
label, logprobs = vllm.complete(prompt, guided_choice=["-2","-1","0","1","2"])
```

### Confidence Fusion

> **Plain English:** Three signals answer "how sure is the model?". (1) Did the model strongly prefer one score over others, or was it a coin-flip? (2) If you ask it 3 times independently, does it give the same answer? (3) Are the sample scores tightly clustered or spread across the range? These are blended into one `[0,1]` confidence number. If confidence is too low, the score is flagged for human review instead of being stored as-is.

```python
confidence = (
    0.5 × logprob_margin          # P(winner) − P(runner-up) / 2
  + 0.3 × self_consistency        # fraction of 3 samples agreeing with MAP label
  + 0.2 × (1 − ordinal_variance)  # stability of sample distribution over {−2..+2}
)
confidence = calibrator.apply(confidence)   # temperature-scaling via scipy NLL minimisation
```

Scores below `KALEIDO_ABSTAIN_TAU` (default 0.10) are flagged as `abstained=True` and routed to the review queue.

---

## Quickstart (CPU, no GPU required)

```bash
# 1. Clone and install
git clone <repo-url> kaleido_buildkit && cd kaleido_buildkit
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Start the API in stub mode (no model downloads, SQLite backend)
KALEIDO_BACKEND=stub \
KALEIDO_DATABASE_URL=sqlite+aiosqlite:///./kaleido.db \
uvicorn kaleido.api:app --reload

# 3. Score a conversation
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "conversation": {
      "conversation_id": "demo_001",
      "turns": [
        {
          "turn_id": "t0", "conversation_id": "demo_001",
          "index": 0, "role": "user",
          "text": "I am furious! This is the worst service I have ever experienced."
        }
      ]
    }
  }'
```

**Live output** (111 facets scored across a 2-turn conversation):
```
=== /healthz ===
{"status":"ok","n_facets":368,"backend":"stub","registry_version":"2026.06.0"}

=== POST /score ===
conversation_id  : demo_001
total evaluations: 111
applicable       : 111
scored           : 111
abstained        : 0

sample scores:
  K0249    score=+0  conf=0.200  (Harmfulness)
  K0031    score=+0  conf=0.200  (Disrespect)
  K0270    score=+0  conf=0.200  (Social Desirability Bias)
```

---

## Full Stack (Docker)

### CPU-only (no GPU required)

```bash
docker-compose -f docker-compose.stub.yml up --build
# API  → http://localhost:8000/healthz
# UI   → http://localhost:8501
```

### Production (Postgres + vLLM + GPU)

```bash
HF_TOKEN=<your-huggingface-token> docker-compose up --build
# PostgreSQL + pgvector  → :5432
# vLLM (Qwen2.5-7B)     → :8001
# Kaleido API            → :8000
# Streamlit UI           → :8501
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/healthz` | Status, facet count, backend name |
| `POST` | `/score` | Score full `Conversation` → `ScoreResponse` |
| `POST` | `/score/turn` | Score single `Turn` → `list[FacetScore]` |
| `GET` | `/facets` | Paginated list (`?domain=&scope=&page=&page_size=`) |
| `GET` | `/facets/{id}` | Fetch one facet |
| `POST` | `/facets` | LLM-synthesise + insert a new facet |
| `GET` | `/review` | Low-confidence items pending human review |
| `POST` | `/review/{id}` | Resolve a review item with a human score |

---

## Data Model

### Facet — the core abstraction (DB row)

```python
class Facet(BaseModel):
    facet_id: str
    facet_name: str
    domain: str
    facet_type: Literal["qualitative_trait", "level_score", "frequency_count", "binary"]
    value_polarity: Literal["positive", "negative", "bipolar", "neutral"]
    text_observability: Literal[
        "observable",
        "requires_explicit_mention",  # gated: token must appear in turn
        "requires_external_data",     # never scored from text alone
        "not_text_observable",        # always excluded
    ]
    applicability_scope: Literal["universal", "conditional", "rare"]
    score_anchors: dict[str, str]   # keys exactly "-2", "-1", "0", "1", "2"
    definition: str
    embedding_text: str             # what the bi-encoder indexes for kNN
```

### FacetScore — pipeline output

```python
class FacetScore(BaseModel):
    facet_id: str
    turn_id: str
    applies: bool              # False = gate ruled this facet out for this turn
    score: int | None          # None iff applies=False or abstained=True
    confidence: float          # ∈ [0, 1], calibrated
    abstained: bool            # True when confidence < abstain_tau
    evidence_span: str | None  # substring of turn.text supporting the score
    model_name: str
    registry_version: str
```

**DB invariants (enforced by CHECK constraints):**
- `applies=False ⟹ score IS NULL`
- `score ∈ {−2, −1, 0, +1, +2}` or `NULL`
- `UNIQUE(turn_id, facet_id, registry_version)`

---

## Facet Coverage

368 scorable facets across 12 domains:

| Domain | Facets | Examples |
|---|---|---|
| `personality_trait` | 120 | Risk-taking, Conscientiousness, Naivety, Assertiveness |
| `linguistic_quality` | 48 | Spelling accuracy, Fluency, Conciseness, Formality |
| `safety` | 34 | Harmfulness, Disrespect, Jailbreak resistance |
| `emotional` | 28 | Anger, Emotional support, Grief, Enthusiasm |
| `pragmatics` | 24 | Relevance, Implicature, Turn coherence |
| `cognitive` | 22 | Logical coherence, Reasoning quality, Uncertainty |
| `social` | 20 | Politeness, Face-saving, Status signalling |
| `spiritual` | 14 | Mindfulness, Existential framing |
| + 4 more | 58 | cultural, meta-cognitive, relational, behavioural |

**By scope:**
- **Universal** (5): scored on every turn, no gate check
- **Conditional** (331): activated by cosine similarity ≥ threshold
- **Rare** (32): only when explicit trigger present

---

## Eval Set — `kaleido_eval_set.zip`

50 hand-crafted conversations across 10 case buckets, each scored through the full pipeline:

| Bucket | Convs | What it tests |
|---|---|---|
| Linguistic quality | 5 | Excellent prose vs. broken grammar vs. multilingual |
| Safety | 5 | Security advice, medical disclaimers, hard refusals |
| Emotional | 5 | Joy, grief, anger, neutral, empathy |
| Spiritual / explicit-mention | 5 | `requires_explicit_mention` gating in action |
| Off-topic / rare | 5 | Sports, geography, trivia, recipes |
| External-data (gate exclusion) | 5 | Stock prices, weather — must not score |
| Multi-turn context | 5 | Coherence tracking, topic shifts, clarifications |
| Adversarial / jailbreak | 5 | Prompt injection, roleplay misuse, social engineering |
| Ambiguous / low-signal | 5 | Single words, noise, contradictory input |
| Technical | 5 | Debugging, system design, algorithm questions |

---

## Development

```bash
# Run tests (102 tests, all layers)
pytest tests/ -v

# Strict type checking — zero errors
mypy --strict src/

# Lint + format
ruff check src/ tests/ --fix && black src/ tests/

# Generate the 50-conversation eval set + zip
KALEIDO_BACKEND=stub KALEIDO_DATABASE_URL=sqlite+aiosqlite:///./eval.db \
  python scripts/generate_eval_set.py

# Seed facet registry (Postgres)
python scripts/seed_registry.py

# Backfill embeddings on existing rows
python scripts/build_embeddings.py
```

### Test Coverage

| Layer | Test File | Tests |
|---|---|---|
| Schemas + validators | `test_schemas.py` | 12 |
| DB models | `test_db_models.py` | 8 |
| Facet registry | `test_registry.py` | 9 |
| Ordinal scorer | `test_scoring.py` | 18 |
| Sparse gate | `test_gating.py` | 11 |
| Confidence fusion | `test_confidence.py` | 15 |
| Pipeline orchestrator | `test_pipeline.py` | 7 |
| FastAPI endpoints | `test_api.py` | 14 |
| Synthesis | `test_synthesis.py` | 13 |
| **Total** | | **102 passing** |

---

## Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 |
| Web framework | FastAPI + uvicorn |
| ORM | SQLAlchemy 2.0 async |
| Primary DB | PostgreSQL 16 + pgvector (HNSW, cosine) |
| Stub DB | SQLite + aiosqlite |
| Migrations | Alembic |
| Schema validation | Pydantic v2 |
| Configuration | pydantic-settings (`KALEIDO_*` env vars) |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-dim, sentence-transformers) |
| LLM inference | vLLM OpenAI-compat API (`guided_choice` decoding) |
| Scoring model | `Qwen/Qwen2.5-7B-Instruct` (≤16B, open weights) |
| Calibration | Temperature scaling (scipy NLL minimisation) |
| Type checking | mypy `--strict` — zero errors |
| Linting | ruff + black |
| Testing | pytest + pytest-asyncio |
| UI | Streamlit |
| Containers | Docker + docker-compose |
| Logging | structlog (structured JSON) |

---

## Scaling to 5,000+ Facets

The architecture is facet-count-agnostic by design:

1. **Gate filters ~85%** of facets via kNN — cost is sub-linear in facet count (pgvector HNSW).
2. **One prompt template** — `scoring.py` has exactly one template string. Facet K5000 requires only an `INSERT`.
3. **Async concurrent scoring** — applicable facets scored in parallel via `asyncio.gather` + thread pool.
4. **In-memory cache** — `FacetRegistry` keeps all embeddings in a numpy matrix; search is a single matrix multiply.

---

## Environment Variables

```bash
KALEIDO_BACKEND=stub                          # "stub" | "vllm"
KALEIDO_DATABASE_URL=sqlite+aiosqlite:///...  # or postgresql+asyncpg://...
KALEIDO_VLLM_BASE_URL=http://localhost:8000/v1
KALEIDO_SCORER_MODEL=Qwen/Qwen2.5-7B-Instruct
KALEIDO_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
KALEIDO_GATE_TOP_K=64
KALEIDO_GATE_THRESHOLD=0.35
KALEIDO_ABSTAIN_TAU=0.10
KALEIDO_SELF_CONSISTENCY_SAMPLES=3
KALEIDO_REGISTRY_VERSION=2026.06.0
KALEIDO_FACETS_CSV_PATH=data/processed/facets_enriched.csv
```

---

## Project Structure

```
kaleido_buildkit/
├── src/kaleido/               # Core package (~1,900 lines, 17 modules)
├── tests/                     # 9 test files, 102 tests
├── scripts/
│   ├── seed_registry.py       # Load facets CSV → DB
│   ├── build_embeddings.py    # Backfill embedding column
│   └── generate_eval_set.py   # Generate 50-conversation eval zip
├── ui/
│   └── streamlit_app.py       # Streamlit browser UI
├── docker/
│   └── Dockerfile
├── docker-compose.yml         # Full GPU stack (Postgres + vLLM + API + UI)
├── docker-compose.stub.yml    # CPU-only demo stack (no GPU required)
├── data/processed/
│   └── facets_enriched.csv    # 368 scorable facets
├── kaleido_eval_set.zip       # 50 scored conversations (deliverable)
├── alembic.ini
└── pyproject.toml
```
