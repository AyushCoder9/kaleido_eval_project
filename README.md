# Kaleido — Facet-as-Data Conversation Evaluation Engine

> **Production-grade, scale-to-5000-facets conversation scorer.**
> Every facet is a database row. No facet name is hardcoded anywhere in the pipeline.

---

## What It Does

Kaleido scores every conversation turn across **368 distinct facets** — spanning linguistic quality, pragmatics, safety, emotion, personality, and more — using a strict 5-stage pipeline backed by constrained LLM generation.

```
Turn ──▶ [1] Ingest ──▶ [2] Sparse Gate ──▶ [3] Applicability ──▶ [4] Score ──▶ [5] Calibrate ──▶ FacetScore[]
```

Each stage is independently testable. The system handles 368 facets today and scales to **5,000+ with zero code changes** — add a row to the database, and the next request picks it up.

---

## Key Design Decisions

| Concern | Decision | Why |
|---|---|---|
| Facet storage | PostgreSQL row (pgvector HNSW) | Add/remove facets without deploys |
| Facet activation | Bi-encoder kNN ∪ universals → rule filter | Scores only ~15% of facets per turn |
| Scoring | One fixed prompt template per (turn, facet) | No per-facet code branches, ever |
| Score scale | Signed ordinal `{−2, −1, 0, +1, +2}` | Directional, centered, DB-constrained |
| N/A handling | `applies=False` boolean (not a 6th score value) | DB `CHECK` enforces `applies=False ⟹ score IS NULL` |
| Confidence | Logprob margin + self-consistency + ordinal variance | 3-signal fusion, temperature-scaled calibration |
| LLM | Qwen2.5-7B-Instruct via vLLM `guided_choice` | Constrained decoding; only `{"-2","-1","0","1","2"}` tokens emitted |
| CPU demo | `KALEIDO_BACKEND=stub` | Zero model downloads, full API surface works |

---

## Architecture

```
src/kaleido/
├── schemas.py        # Pydantic v2 IO contracts (Turn, Facet, FacetScore, …)
├── config.py         # pydantic-settings; all params via KALEIDO_* env vars
├── errors.py         # typed error hierarchy
├── embedding.py      # TextEncoder protocol: BGEEmbedder | HashStubEmbedder
├── registry.py       # FacetRegistry: CSV seed → pgvector kNN search
├── gating.py         # FacetGate: bi-encoder retrieve ∪ universals + rule verify
├── scoring.py        # OrdinalScorer: VLLMBackend | StubBackend + single prompt template
├── confidence.py     # fuse_confidence() + Calibrator (temperature scaling via NLL)
├── pipeline.py       # EvaluationPipeline: async 5-stage orchestrator
├── synthesis.py      # synthesize_contract(): LLM-generated Facet schema
├── api.py            # FastAPI: 8 endpoints, lifespan wires all components
└── db/
    ├── base.py       # async engine + session factory (contextmanager)
    ├── models.py     # SQLAlchemy 2.0 ORM (pgvector / SQLite dual dialect)
    └── migrations/   # Alembic; 0001_initial.py creates all tables + indexes
```

### Sparse Facet Activation (SFA)

The gate fires on typically **<20% of all facets** per turn:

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

### Scoring: One Prompt, Zero Branching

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
