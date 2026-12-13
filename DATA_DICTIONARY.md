# Data Dictionary — Kaleido Facet Registry

> This registry belongs to the original Python research engine. The current support QA workspace in `web/` uses a fixed, smaller set of customer-support criteria and does not load this registry at runtime.

Two processed artifacts are produced from `data/raw/facets_raw.csv` by the
scripts in `data_prep/`:

| File | Rows | Purpose |
|---|---|---|
| `data/processed/facets_clean.csv` | 398 | Normalized, de-duplicated, fully provenanced facet list. |
| `data/processed/facets_enriched.csv` | 398 | Adds the engineered scoring-contract columns used by the engine. |

> **Why 398 and not 300?** The raw file contains **399 entries**. Cleaning removes
> **1 exact duplicate** (revealed only after construct-prefix extraction) and
> classifies **30** entries as category headers, leaving **368 scorable facets**.
> The brief says "300 data points" but ships 399 — we treat the brief's 300 as a
> floor and the architecture is validated to scale to ≥5,000 (see `TECHNICAL_PLAN.md`).

---

## 1. Cleaning provenance columns (`facets_clean.csv`)

| Column | Type | Description |
|---|---|---|
| `facet_id` | str | Stable registry key, `K0001`…`K0398`. Primary key everywhere downstream. |
| `raw_text` | str | The original, untouched string. Kept for full auditability. |
| `facet_name` | str | Cleaned display name: unicode-normalized, numbering & trailing colon stripped, whitespace collapsed, construct prefix removed. |
| `row_kind` | enum | `facet` (scorable) or `category_header` (a group label such as *"HEXACO Personality Inventory Facets:"*). Headers are retained but excluded from scoring. |
| `source_ref` | str | Original numeric ID when the row was numbered (e.g. `793`). These range **516–967**, evidence the list was sampled from a ~1,000-facet pool — directly supporting the 5,000-facet scaling requirement. |
| `source_construct` | str | The label that preceded an embedded colon, e.g. *"Sufi practice"* in *"Sufi practice: Dhikr repetitions / day"*. A high-precision domain signal. |
| `had_numbering` | bool | Provenance: a numbering prefix was stripped. |
| `had_trailing_colon` | bool | Provenance: a trailing colon was found (drives header detection). |
| `was_unicode_normalized` | bool | Provenance: NFKC / typographic normalization changed the string. |

**Cleaning rules (deterministic, reproducible — see `data_prep/01_clean_facets.py`):**

1. **Unicode** → NFKC, plus en/em-dash → `-` and curly → straight quotes.
2. **Numbering** → `^\d+\.\s*` captured to `source_ref`, removed from name.
3. **Headers** → any row ending in `:` becomes `category_header` (one clean,
   documentable rule rather than 30 hand-judged cases).
4. **Construct prefix** → a short (`≤5` token) label before a single inner colon
   is moved to `source_construct`.
5. **De-duplication** → exact match on the normalized lower-cased name.

---

## 2. Engineered evaluation columns (`facets_enriched.csv`)

Every engineered column exists to drive a **specific stage** of the engine — none is decorative.

| Column | Type / values | Drives | Description |
|---|---|---|---|
| `domain` | 12-way enum | **Router** | Top-level taxonomy. Includes the four pillars named in the brief — `linguistic_quality`, `pragmatics`, `safety`, `emotion_affect` — plus `personality_trait`, `cognitive_numerical`, `spiritual_religious`, `clinical_health`, `leadership_org`, `values_morality`, `social_relational`, `lifestyle_behavior`. |
| `subdomain` | str | Router / analytics | Finer grouping, sourced from `source_construct` when available. |
| `facet_type` | `qualitative_trait` \| `level_score` \| `frequency_count` \| `binary` | **Anchor synthesis** | How the facet is measured, which determines the *shape* of the rubric. |
| `value_polarity` | `positive` \| `negative` \| `bipolar` \| `neutral` | **Aggregation** | Whether a higher score is desirable, undesirable, directional, or merely descriptive. Lets dashboards aggregate correctly without per-facet special-casing. |
| `text_observability` | `observable` \| `requires_explicit_mention` \| `requires_external_data` \| `not_text_observable` | **Applicability gate** | Can this facet even be judged from a text turn? `FSH level` needs lab data; `Dhikr repetitions / day` needs the speaker to mention it; `Spelling Accuracy` is always observable. |
| `applicability_scope` | `universal` \| `conditional` \| `rare` | **Applicability gate** | `universal` facets (9) score on **every** turn; `conditional` (307) only when the gate retrieves them; `rare` (52) almost never fire. This is the core of Sparse Facet Activation. |
| `score_scale` | `"-2,-1,0,1,2"` | Scorer | The five **ordered, centered, signed** integers. `0` = neutral / no-evidence; sign = direction. "Not Applicable" is emitted by the gate, *not* as a sixth score. |
| `score_anchors_json` | JSON {label→text} | **Scorer (as data)** | The rubric: a textual definition for each of the five integers, synthesized by `facet_type` + `polarity`. Injected into the scorer as **data**, never as bespoke prompt code. |
| `definition` | str | Scorer | One-line operational instruction the scorer reads at inference time. |
| `embedding_text` | str | **Retrieval index** | `name | construct | domain | definition` — the text embedded to build the sparse-activation vector index. |
| `difficulty` | `easy` \| `medium` \| `hard` | Calibration | Prior on scoring difficulty (external-data facets are `hard`). Feeds confidence priors and review routing. |
| `domain_confidence` | `high` \| `medium` \| `low` | Active learning | Confidence of the rule-based classifier. |
| `needs_review` | bool | **Active-learning queue** | `True` when the cold-start classification is uncertain or the facet needs external data. 101/368 flagged — these are the first items an LLM/human refines. |
| `version` | str | Governance | Registry schema version (`2026.06.0`). |

### Score scale rationale

We use **{-2, -1, 0, +1, +2}** rather than 0–4 or 1–5 because:

- **Centered** — `0` is a true "no evidence / neutral" midpoint, which matches how
  most facets behave on an arbitrary turn (absent, not low).
- **Signed** — polarity-aware aggregation is just arithmetic; a `negative`-polarity
  facet scoring `+2` and a `positive`-polarity facet scoring `-2` are both "bad"
  and can be combined after a sign flip.
- **Ordinal** — the five values are ordered, enabling ordinal-regression confidence
  (variance around an expected value) rather than flat classification.

### Distribution snapshot (368 scorable facets)

```
domain        personality_trait 229 | spiritual_religious 35 | lifestyle_behavior 23
              emotion_affect 21 | clinical_health 18 | cognitive_numerical 12
              social_relational 9 | values_morality 7 | safety 5 | leadership_org 5
              linguistic_quality 3 | pragmatics 1
facet_type    qualitative_trait 288 | frequency_count 40 | level_score 39 | binary 1
applicability universal 9 | conditional 307 | rare 52
needs_review  101
```

> **Insight that shapes the architecture:** the supplied pool is dominated by
> *conditional* and *rare* facets that do **not** apply to an arbitrary turn. A
> system that naively scores all N facets per turn would emit mostly meaningless
> numbers and waste ~98% of its compute. Kaleido instead **activates only the
> facets the gate proves relevant** — see `TECHNICAL_PLAN.md`.
