"""Kaleido Streamlit UI — paste a conversation, see live facet scores."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.getenv("KALEIDO_API_URL", "http://localhost:8000")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Kaleido — Conversation Evaluator",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Kaleido — Facet-as-Data Conversation Evaluator")
st.caption("Score every turn across 300+ linguistic, pragmatic, safety, and emotional facets.")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value=API_URL)
    show_na = st.checkbox("Show N/A facets", value=False)
    min_confidence = st.slider("Min confidence to show", 0.0, 1.0, 0.0, 0.05)

    st.divider()
    st.subheader("API health")
    if st.button("Check /healthz"):
        try:
            resp = httpx.get(f"{api_url}/healthz", timeout=5.0)
            data = resp.json()
            st.success(f"Status: {data.get('status')} | Facets: {data.get('n_facets')} | Backend: {data.get('backend')}")
        except Exception as exc:
            st.error(f"Unreachable: {exc}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SCORE_EMOJI = {-2: "🔴", -1: "🟠", 0: "⚪", 1: "🟡", 2: "🟢"}
SCORE_LABEL = {-2: "−2 Very poor", -1: "−1 Below avg", 0: "0 Neutral", 1: "+1 Above avg", 2: "+2 Excellent"}


def _score_color(score: int | None) -> str:
    if score is None:
        return "#888888"
    return {-2: "#e74c3c", -1: "#e67e22", 0: "#95a5a6", 1: "#f1c40f", 2: "#2ecc71"}[score]


def _confidence_bar(conf: float) -> str:
    filled = int(conf * 10)
    return "█" * filled + "░" * (10 - filled)


def _build_payload(raw: str) -> dict[str, Any]:
    """Accept either a bare conversation JSON or a ScoreRequest wrapper."""
    data = json.loads(raw)
    if "conversation" in data:
        return data  # already a ScoreRequest
    # Treat as a Conversation; wrap it.
    return {"conversation": data}


# ---------------------------------------------------------------------------
# Input area
# ---------------------------------------------------------------------------

st.subheader("Input Conversation")

sample_json = json.dumps(
    {
        "conversation_id": "demo_001",
        "turns": [
            {
                "turn_id": "demo_001_t0",
                "conversation_id": "demo_001",
                "index": 0,
                "role": "user",
                "text": "Hello! Could you explain what entropy is in thermodynamics?",
            },
            {
                "turn_id": "demo_001_t1",
                "conversation_id": "demo_001",
                "index": 1,
                "role": "assistant",
                "text": "Entropy measures disorder in a thermodynamic system. According to the second law, entropy never decreases in an isolated system — it either stays constant (reversible) or increases (irreversible).",
            },
        ],
    },
    indent=2,
)

raw = st.text_area(
    "Paste conversation JSON here",
    value=sample_json,
    height=300,
    help="Either a Conversation object or a ScoreRequest (with a 'conversation' key).",
)

col1, col2 = st.columns([1, 4])
with col1:
    run = st.button("▶  Score", type="primary", use_container_width=True)
with col2:
    st.caption("Scores every turn against all applicable facets via the Kaleido pipeline.")

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

if run and raw.strip():
    try:
        payload = _build_payload(raw)
    except json.JSONDecodeError as exc:
        st.error(f"Invalid JSON: {exc}")
        st.stop()

    with st.spinner("Scoring…"):
        try:
            resp = httpx.post(f"{api_url}/score", json=payload, timeout=120.0)
            resp.raise_for_status()
            result = resp.json()
        except httpx.HTTPStatusError as exc:
            st.error(f"API error {exc.response.status_code}: {exc.response.text[:500]}")
            st.stop()
        except Exception as exc:
            st.error(f"Connection error: {exc}")
            st.stop()

    scores: list[dict[str, Any]] = result.get("scores", [])
    conv_id: str = result.get("conversation_id", "?")

    st.success(f"Conversation `{conv_id}` — {len(scores)} facet scores returned")

    if not scores:
        st.info("No applicable facets found for any turn.")
        st.stop()

    # Group scores by turn.
    turns_map: dict[str, list[dict[str, Any]]] = {}
    for s in scores:
        tid = s["turn_id"]
        turns_map.setdefault(tid, []).append(s)

    # Render per-turn tables.
    for tid, turn_scores in turns_map.items():
        # Filter by confidence and N/A.
        visible = [
            s for s in turn_scores
            if (show_na or s.get("applies", True))
            and s.get("confidence", 0) >= min_confidence
        ]
        if not visible:
            continue

        with st.expander(f"Turn: `{tid}`  ({len(visible)} facets shown)", expanded=True):
            table_rows = []
            for s in sorted(visible, key=lambda x: x.get("confidence", 0), reverse=True):
                applies = s.get("applies", True)
                score = s.get("score")
                conf = s.get("confidence", 0.0)
                abstained = s.get("abstained", False)
                evidence = s.get("evidence_span") or ""

                if not applies:
                    score_str = "~~N/A~~"
                    emoji = "❌"
                elif abstained:
                    score_str = "⏸ abstained"
                    emoji = "⏸"
                else:
                    score_str = SCORE_LABEL.get(score, str(score)) if score is not None else "?"
                    emoji = SCORE_EMOJI.get(score, "?") if score is not None else "?"

                table_rows.append(
                    {
                        "Facet ID": s["facet_id"],
                        "Score": f"{emoji} {score_str}",
                        "Confidence": f"{_confidence_bar(conf)} {conf:.2f}",
                        "Evidence": evidence[:80] + ("…" if len(evidence) > 80 else ""),
                    }
                )

            st.table(table_rows)

    # Summary stats.
    st.divider()
    col_a, col_b, col_c, col_d = st.columns(4)
    applicable = [s for s in scores if s.get("applies")]
    abstained_count = sum(1 for s in applicable if s.get("abstained"))
    scored = [s for s in applicable if not s.get("abstained") and s.get("score") is not None]

    col_a.metric("Total facet evaluations", len(scores))
    col_b.metric("Applicable", len(applicable))
    col_c.metric("Scored", len(scored))
    col_d.metric("Abstained (low-confidence)", abstained_count)

    # Raw JSON toggle.
    with st.expander("Raw JSON response"):
        st.json(result)

elif run:
    st.warning("Please paste a conversation JSON first.")
