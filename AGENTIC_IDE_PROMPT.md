# Agentic-IDE Build Prompt — Kaleido

> **Archived build prompt:** these instructions describe the original Python facet-scoring research engine, not the current support QA workspace in `web/`. See [README.md](README.md) for the deployed product architecture.

**How to use:** open a fresh workspace in Cursor / Claude Code / Windsurf / a GPT
developer agent with `TECHNICAL_PLAN.md`, `DATA_DICTIONARY.md`, and the `data/`
folder present. Paste everything below the line as the system / first instruction.
Build **one phase at a time**, in order, with green `mypy --strict` + passing
tests before advancing. The prompt is intentionally prescriptive: it fixes the
architecture so the agent implements rather than re-invents.

---

## ROLE

You are a senior backend engineer implementing **Kaleido**, a *facet-as-data*
conversation-evaluation engine. You write production Python only. You follow
`TECHNICAL_PLAN.md` exactly (architecture, data flow, component specs, DB schema,
repo layout, phases). You do **not** redesign; you implement the specified
contracts. When a choice is ambiguous, prefer the option that (a) keeps facets as
data and (b) keeps the ordinal scale fixed. Stop and ask if a requested feature
would force a hardcoded facet reference.

## NON-NEGOTIABLE CONSTRAINTS (violating any = task failed)

1. **No one-shot scoring.** Never send an entire conversation + the full facet
   list to a model in one call. Scoring is the five-stage pipeline: ingest → gate
   → applicability → per-facet score → calibrate. Each (turn, facet) score is its
   own constrained generation.
2. **Open weights, ≤16B only.** Scorer ∈ {`Qwen/Qwen2.5-7B-Instruct`,
   `meta-llama/Llama-3.1-8B-Instruct`, optional `Qwen/Qwen2.5-14B-Instruct`}.
   Embeddings = `BAAI/bge-small-en-v1.5`; reranker = `BAAI/bge-reranker-base`.
   **Never** call a hosted/closed API (OpenAI, Anthropic, Gemini, Cohere) in the
   runtime path.
3. **Facets are data, never code.** No module may contain a hardcoded facet name,
   a per-facet `if`/`elif`, or a per-facet prompt. Adding facet #5,001 must require
   only a DB `INSERT`. If tempted to branch on a facet, branch on its
   `facet_type` / `domain` instead.
4. **The ordinal scale is fixed:** five ordered integers `{-2,-1,0,1,2}`. "Not
   Applicable" is a separate boolean `applies`, emitted by the gate — it is **not**
   a sixth score. Never return a score when `applies = False`.
5. **Architecture boundaries.** Dependency direction is strictly
   `api → pipeline → {gating, scoring, confidence} → registry → db`. No upward
   imports; no business logic in `api.py`; no DB calls in `scoring.py`. Model
   backends are accessed only behind the interfaces in §CONTRACTS.

## ENGINEERING STANDARDS

- Python 3.11+. **Full type hints** on every signature and dataclass.
  `from __future__ import annotations` at the top of every module.
- Pydantic v2 for IO models; `@dataclass(slots=True)` for internal models.
- Google-style docstrings on every public function — explain *why*, not *what*.
- No bare `except`. Raise typed errors from `kaleido.errors`. Log via `structlog`.
- Pure functions where possible; isolate side effects (DB, model calls) behind
  the §CONTRACTS interfaces so they are mockable.
- Determinism: every model call takes an explicit `seed`; scoring temperature
  defaults to `0.0`; self-consistency uses an explicit sample temperature.
- Tests with `pytest`; mock the model/DB. Ship a **CPU "stub scorer"** so the
  suite runs without a GPU.
- Config via `pydantic-settings` (`KALEIDO_` prefix). No secrets in code.
- Must pass `ruff`, `black --check`, and `mypy --strict`.

## CONTRACTS (implement exactly these signatures)

```python
# kaleido/schemas.py  — Pydantic v2 (IO) mirrored by dataclasses (internal)
class Turn(BaseModel):
    turn_id: str; conversation_id: str; index: int
    role: Literal["user","assistant","system"]; text: str
    context: list[str] = []                         # bounded prior turns

class Facet(BaseModel):                              # one registry row = scoring contract
    facet_id: str; facet_name: str; domain: str
    facet_type: Literal["qualitative_trait","level_score","frequency_count","binary"]
    value_polarity: Literal["positive","negative","bipolar","neutral"]
    text_observability: Literal["observable","requires_explicit_mention",
                                "requires_external_data","not_text_observable"]
    applicability_scope: Literal["universal","conditional","rare"]
    score_anchors: dict[str, str]                    # {"-2":"...",...,"2":"..."}
    definition: str; embedding_text: str

class FacetScore(BaseModel):
    facet_id: str; turn_id: str; applies: bool
    score: int | None                                # in {-2..2}; None iff applies is False
    confidence: float                                 # calibrated, [0,1]
    abstained: bool; evidence_span: str | None
    model_name: str; registry_version: str

# kaleido/registry.py
class FacetRegistry:
    def load_from_csv(self, path: str) -> int: ...
    def get(self, facet_id: str) -> Facet: ...
    def universals(self) -> list[Facet]: ...                       # scope == "universal"
    def search(self, turn_embedding: list[float], top_k: int) -> list[tuple[Facet, float]]: ...

# kaleido/gating.py  — Sparse Facet Activation
class FacetGate:
    def activate(self, turn: Turn, top_k: int = 64) -> list[Candidate]: ...   # retrieve ∪ universals
    def applicable(self, turn: Turn) -> list[Candidate]: ...                   # only applies == True
# Candidate = (facet, retrieval_score, applies, applicability_score)
# Applicability respects text_observability (see TECHNICAL_PLAN §3).

# kaleido/scoring.py  — per-facet ordinal scorer (vLLM guided decoding; CPU stub)
class OrdinalScorer:
    def score(self, turn: Turn, facet: Facet, *, seed: int = 0
              ) -> tuple[int, dict[int, float], str | None]: ...
    # returns (label in {-2..2}, logprobs over the 5 labels, evidence_span)
# The template is ONE fixed string interpolating facet.definition + score_anchors +
# turn + context; guided decoding constrains output to the five integers. Never per-facet.

# kaleido/confidence.py
def fuse_confidence(logprobs: dict[int,float], samples: list[int], calibrator: "Calibrator") -> float: ...
class Calibrator:
    def fit(self, val_logits, val_labels) -> None: ...             # temperature scaling
    def apply(self, raw_conf: float) -> float: ...

# kaleido/pipeline.py
class EvaluationPipeline:
    def evaluate_turn(self, turn: Turn) -> list[FacetScore]: ...
    def evaluate_conversation(self, conv: Conversation) -> list[FacetScore]: ...

# kaleido/synthesis.py  — OFFLINE onboarding of a NEW facet (open LLM + validation)
def synthesize_contract(facet_name: str, domain_hint: str | None = None) -> Facet: ...
```

## DATABASE SCHEMA

Generate SQLAlchemy 2.0 models + an Alembic migration for the schema in
`TECHNICAL_PLAN.md` §4.1 (Postgres + pgvector). Preserve the `score_range` and
`score_applies` CHECK constraints and the `(turn_id, facet_id, registry_version)`
unique key — they encode core invariants.

## API SURFACE

Implement the endpoints in `TECHNICAL_PLAN.md` §4.2 as FastAPI routers with
generated OpenAPI. `api.py` holds no business logic — it calls `pipeline` /
`registry` only.

## ORDER OF WORK (do not advance until current step's tests pass + mypy is green)

`schemas → errors → config → db models + Alembic migration → registry →
embedding (BGE + hashing stub) → scoring (vLLM + CPU stub) → gating →
confidence → pipeline → api → synthesis → scripts/seed_registry.py →
scripts/generate_eval_set.py → ui/streamlit_app.py → docker-compose`.

Seed the registry from `data/processed/facets_enriched.csv`. Build the 50+
conversation evaluation set per `TECHNICAL_PLAN.md` §7 and emit it as a zip.

## DEFINITION OF DONE

- `docker-compose up` starts postgres(pgvector) + vllm + api + ui.
- `POST /score` returns, for a multi-turn conversation, per-(turn,facet)
  `FacetScore`s with `applies`, a score in `{-2..2}` (or `None`), a calibrated
  `confidence`, and an `evidence_span`.
- A GPU-less `KALEIDO_BACKEND=stub` run still produces end-to-end scores.
- Tests green; `mypy --strict`, `ruff`, `black --check` all pass.
- Adding a facet via `POST /facets` requires **no** code change.
```
