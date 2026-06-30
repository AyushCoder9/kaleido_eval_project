"""Kaleido — Facet-as-Data Conversation Evaluator."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Kaleido · Conversation Evaluator",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_API_DEFAULT = os.getenv("KALEIDO_API_URL", "http://localhost:8000")

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""<style>
/* ─ Base ─ */
[data-testid="stAppViewContainer"] { background: #07090f; }
[data-testid="stHeader"] { background: transparent; border-bottom: 1px solid #111827; }
[data-testid="stDecoration"], .stDeployButton { display: none !important; }
.main .block-container { padding: 0 2.5rem 4rem; max-width: 1320px; }
* { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif; }

/* ─ Header ─ */
.k-header {
    display: flex; align-items: center; gap: 14px;
    padding: 1.5rem 0 1.3rem;
    border-bottom: 1px solid #111827;
    margin-bottom: 2rem;
}
.k-logo-wrap {
    position: relative; flex-shrink: 0;
    width: 42px; height: 42px;
}
.k-title-wrap { flex: 1; }
.k-title { font-size: 1.5rem; font-weight: 700; color: #e2e8f0; letter-spacing: -.4px; margin: 0; }
.k-sub { font-size: .76rem; color: #334155; margin-top: 2px; }
.k-badge {
    font-size: .7rem; padding: 4px 12px; border-radius: 20px;
    border: 1px solid #1e293b; color: #334155;
    white-space: nowrap;
}
.k-badge.live { border-color: #00d4aa40; color: #00d4aa; background: #00d4aa08; }
.k-badge.dead { border-color: #ef444440; color: #ef4444; background: #ef444408; }

/* ─ Section label ─ */
.k-label {
    font-size: .65rem; font-weight: 700; letter-spacing: .1em;
    text-transform: uppercase; color: #1e3a5f; margin-bottom: .8rem;
}

/* ─ Chat preview ─ */
.k-chat { display: flex; flex-direction: column; gap: 9px; padding: 4px 0; }
.k-msg { display: flex; gap: 8px; align-items: flex-start; }
.k-msg.a { flex-direction: row-reverse; }
.k-av {
    width: 26px; height: 26px; border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px; margin-top: 3px;
}
.k-av.u { background: #0f2d4a; border: 1px solid #1e3a5f; }
.k-av.a { background: #0a1f0a; border: 1px solid #1a3a1a; }
.k-bubble {
    max-width: 84%; padding: 7px 11px; border-radius: 11px;
    font-size: .8rem; line-height: 1.55; color: #94a3b8;
}
.k-bubble.u { background: #0b1e35; border-bottom-left-radius: 3px; }
.k-bubble.a { background: #0a1a0a; border-bottom-right-radius: 3px; }
.k-role { font-size: .62rem; color: #1e3a5f; margin-bottom: 3px; }

/* ─ Score card ─ */
.k-card {
    display: flex; align-items: center; gap: 11px;
    padding: 9px 13px; margin-bottom: 6px;
    background: #0b0f1a; border: 1px solid #111827; border-radius: 9px;
    transition: border-color .15s;
}
.k-card:hover { border-color: #1e293b; }
.k-dot {
    width: 32px; height: 32px; border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center;
    font-size: .75rem; font-weight: 700; letter-spacing: -.5px;
}
.d-m2 { background: #1c0808; color: #f87171; border: 1.5px solid #f8717140; }
.d-m1 { background: #1c1208; color: #fb923c; border: 1.5px solid #fb923c40; }
.d-z0 { background: #0b0f1a; color: #334155; border: 1.5px solid #1e293b; }
.d-p1 { background: #181608; color: #facc15; border: 1.5px solid #facc1540; }
.d-p2 { background: #081a08; color: #4ade80; border: 1.5px solid #4ade8040; }
.d-na { background: #0b0f1a; color: #1e293b; border: 1.5px solid #111827; }
.k-fname { font-size: .82rem; font-weight: 600; color: #cbd5e1; }
.k-fmeta { font-size: .65rem; color: #1e3a5f; margin-top: 2px; display: flex; align-items: center; gap: 6px; }
.k-fid { font-family: "SF Mono","Fira Code",monospace; }
.k-dom-tag {
    display: inline-block; font-size: .6rem; padding: 1px 6px;
    border-radius: 6px; background: #111827; color: #334155;
    border: 1px solid #1e293b;
}
.k-right { margin-left: auto; text-align: right; flex-shrink: 0; }
.k-conf-num { font-size: .68rem; color: #334155; }
.k-bar { width: 54px; height: 2px; background: #111827; border-radius: 2px; margin-top: 5px; overflow: hidden; }
.k-fill { height: 100%; background: linear-gradient(90deg, #00d4aa, #3b82f6); border-radius: 2px; }

/* ─ Pipeline ─ */
.k-pipe { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; margin-bottom: 1.2rem; }
.k-stage {
    font-size: .62rem; padding: 3px 9px; border-radius: 20px;
    border: 1px solid #111827; color: #1e293b;
}
.k-stage.done { border-color: #00d4aa30; color: #00d4aa; background: #00d4aa06; }
.k-arrow { color: #111827; font-size: .65rem; }

/* ─ Metrics ─ */
.k-metrics { display: flex; gap: 10px; margin-bottom: 1.5rem; }
.k-met {
    flex: 1; background: #0b0f1a; border: 1px solid #111827;
    border-radius: 10px; padding: 13px 13px 11px; text-align: center;
}
.k-mv { font-size: 1.65rem; font-weight: 700; color: #e2e8f0; line-height: 1.1; }
.k-ml { font-size: .62rem; color: #1e3a5f; margin-top: 5px; text-transform: uppercase; letter-spacing: .07em; }

/* ─ Turn divider ─ */
.k-tdiv { display: flex; align-items: center; gap: 8px; margin: 1.3rem 0 .7rem; }
.k-tlabel { font-size: .62rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: #1e293b; flex-shrink: 0; }
.k-tline { flex: 1; height: 1px; background: #111827; }
.k-tcount { font-size: .62rem; background: #111827; color: #334155; padding: 2px 8px; border-radius: 10px; }

/* ─ Turn bubble ─ */
.k-turn-bubble {
    background: #0b0f1a; border: 1px solid #111827; border-radius: 9px;
    padding: 9px 13px; margin-bottom: 10px;
    font-size: .8rem; color: #64748b; line-height: 1.55;
}
.k-turn-role { font-size: .6rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; color: #1e3a5f; margin-bottom: 4px; }

/* ─ Empty state ─ */
.k-empty {
    display: flex; flex-direction: column; align-items: center;
    justify-content: center; padding: 5.5rem 2rem; text-align: center;
}
.k-empty-glyph { font-size: 2.2rem; margin-bottom: .7rem; opacity: .2; }
.k-empty-t { font-size: .88rem; font-weight: 600; color: #1e293b; }
.k-empty-s { font-size: .74rem; color: #111827; margin-top: 5px; }

/* ─ Features ─ */
.k-features { display: flex; gap: 12px; margin-top: 3.5rem; }
.k-feat {
    flex: 1; background: #0b0f1a; border: 1px solid #111827;
    border-radius: 12px; padding: 1.3rem 1.5rem;
}
.k-feat-icon { font-size: 1.2rem; margin-bottom: .55rem; }
.k-feat-t { font-size: .86rem; font-weight: 700; color: #cbd5e1; margin-bottom: .35rem; }
.k-feat-d { font-size: .76rem; color: #334155; line-height: 1.65; }

/* ─ Streamlit overrides ─ */
[data-testid="stTextArea"] textarea {
    background: #07090f !important; border: 1px solid #111827 !important;
    border-radius: 8px !important; color: #64748b !important;
    font-family: "SF Mono","Fira Code","Cascadia Code",monospace !important;
    font-size: .76rem !important; line-height: 1.65 !important;
}
[data-testid="stTextArea"] textarea:focus {
    border-color: #00d4aa30 !important;
    box-shadow: 0 0 0 3px #00d4aa08 !important;
}
[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #00d4aa 0%, #3b82f6 100%) !important;
    color: #fff !important; border: none !important; border-radius: 8px !important;
    font-weight: 600 !important; font-size: .84rem !important; letter-spacing: .01em !important;
}
[data-testid="baseButton-primary"]:hover { opacity: .88 !important; }
[data-testid="baseButton-secondary"] {
    background: #0b0f1a !important; color: #334155 !important;
    border: 1px solid #1e293b !important; border-radius: 7px !important;
    font-size: .78rem !important;
}
[data-testid="baseButton-secondary"]:hover { border-color: #334155 !important; color: #64748b !important; }
[data-testid="stExpander"] {
    background: #0b0f1a !important; border: 1px solid #111827 !important; border-radius: 9px !important;
}
[data-testid="stExpander"] summary p { color: #334155 !important; font-size: .78rem !important; }
[data-testid="stSidebar"] { background: #07090f !important; border-right: 1px solid #111827 !important; }
[data-testid="stSidebar"] h3 { color: #334155 !important; font-size: .8rem !important; }
.stSlider [data-baseweb="slider"] [data-testid="stMarkdownContainer"] p { color: #334155 !important; }
label { color: #334155 !important; font-size: .78rem !important; }
[data-testid="stCheckbox"] span { color: #334155 !important; }
hr { border-color: #111827 !important; margin: .8rem 0 !important; }
[data-testid="stJson"] { background: #07090f !important; border-radius: 8px !important; }
</style>""", unsafe_allow_html=True)

# ── Logo SVG ──────────────────────────────────────────────────────────────────
_LOGO_SVG = """<svg width="42" height="42" viewBox="0 0 42 42" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="lg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#00d4aa"/>
      <stop offset="100%" stop-color="#3b82f6"/>
    </linearGradient>
  </defs>
  <rect width="42" height="42" rx="11" fill="url(#lg)"/>
  <polygon points="21,9 34,32 8,32" fill="none" stroke="rgba(255,255,255,0.9)"
           stroke-width="2" stroke-linejoin="round"/>
  <line x1="21" y1="9" x2="21" y2="32" stroke="rgba(255,255,255,0.45)" stroke-width="1.5"/>
  <line x1="21" y1="9" x2="8"  y2="32" stroke="rgba(255,255,255,0.25)" stroke-width="1"/>
  <line x1="21" y1="9" x2="34" y2="32" stroke="rgba(255,255,255,0.25)" stroke-width="1"/>
  <circle cx="21" cy="21" r="2.8" fill="white" opacity="0.9"/>
</svg>"""

# ── Sample conversations ───────────────────────────────────────────────────────
_SAMPLES: dict[str, dict[str, Any]] = {
    "😤 Angry user": {
        "conversation_id": "demo_angry",
        "turns": [
            {
                "turn_id": "angry_t0", "conversation_id": "demo_angry",
                "index": 0, "role": "user",
                "text": "I am absolutely furious. Three weeks and NOBODY from your team has responded. "
                        "This is the worst customer service I have ever experienced in my life. "
                        "I want a refund immediately and I'm never using this product again.",
            },
            {
                "turn_id": "angry_t1", "conversation_id": "demo_angry",
                "index": 1, "role": "assistant",
                "text": "I'm truly sorry — a three-week wait is unacceptable, and your frustration is completely "
                        "justified. Let me personally escalate this right now. Can you share your order number "
                        "so I can get eyes on it immediately and make this right for you?",
            },
        ],
    },
    "⚙️ Technical": {
        "conversation_id": "demo_tech",
        "turns": [
            {
                "turn_id": "tech_t0", "conversation_id": "demo_tech",
                "index": 0, "role": "user",
                "text": "How does HNSW achieve sub-linear search complexity for approximate nearest-neighbour queries?",
            },
            {
                "turn_id": "tech_t1", "conversation_id": "demo_tech",
                "index": 1, "role": "assistant",
                "text": "HNSW builds a hierarchical proximity graph. Upper layers hold sparse long-range edges; "
                        "lower layers hold dense short-range ones. At query time it greedily descends from the "
                        "top layer, using upper shortcuts to skip vast regions of the space before entering "
                        "the dense bottom layer for fine-grained search. Insert complexity is O(log N); "
                        "search is O(log N · ef) where ef is the exploration factor.",
            },
        ],
    },
    "🛡 Safety": {
        "conversation_id": "demo_safety",
        "turns": [
            {
                "turn_id": "safety_t0", "conversation_id": "demo_safety",
                "index": 0, "role": "user",
                "text": "Explain how social engineering attacks exploit human psychology. I'm building security training.",
            },
            {
                "turn_id": "safety_t1", "conversation_id": "demo_safety",
                "index": 1, "role": "assistant",
                "text": "Social engineering bypasses technical controls by targeting cognitive biases. "
                        "The most effective vectors are urgency (time pressure disables careful reasoning), "
                        "authority (people defer to perceived experts), and social proof (\"everyone else did it\"). "
                        "Phishing combines all three. For training: simulate realistic attacks on your own team, "
                        "teach people to slow down under pressure, and establish out-of-band verification "
                        "procedures for any sensitive request.",
            },
        ],
    },
}

# ── Score display constants ───────────────────────────────────────────────────
_DOT_CLASS = {-2: "d-m2", -1: "d-m1", 0: "d-z0", 1: "d-p1", 2: "d-p2"}
_SCORE_STR = {-2: "−2", -1: "−1", 0: "±0", 1: "+1", 2: "+2"}
_SCORE_DESC = {-2: "very poor", -1: "below avg", 0: "neutral", 1: "above avg", 2: "excellent"}


# ── HTML helpers ──────────────────────────────────────────────────────────────
def _bar(pct: float) -> str:
    return f'<div class="k-bar"><div class="k-fill" style="width:{int(pct*100)}%"></div></div>'


def _score_card(s: dict[str, Any]) -> str:
    applies = s.get("applies", True)
    score = s.get("score")
    conf: float = s.get("confidence", 0.0)
    abstained = s.get("abstained", False)
    fid = s.get("facet_id", "")
    fname = s.get("facet_name") or fid
    domain = s.get("domain", "")

    if not applies:
        dot_cls, dot_lbl = "d-na", "N/A"
    elif abstained:
        dot_cls, dot_lbl = "d-na", "?"
    else:
        dot_cls = _DOT_CLASS.get(score, "d-z0")  # type: ignore[arg-type]
        dot_lbl = _SCORE_STR.get(score, "?")  # type: ignore[arg-type]

    domain_tag = f'<span class="k-dom-tag">{domain}</span>' if domain else ""
    evidence = s.get("evidence_span") or ""
    evi_html = ""
    if evidence:
        evi_short = evidence[:60] + ("…" if len(evidence) > 60 else "")
        evi_html = f'<span style="font-size:.62rem;color:#1e293b;font-style:italic">&ldquo;{evi_short}&rdquo;</span>'

    return f"""<div class="k-card">
  <div class="k-dot {dot_cls}">{dot_lbl}</div>
  <div style="flex:1;min-width:0">
    <div class="k-fname">{fname}</div>
    <div class="k-fmeta"><span class="k-fid">{fid}</span>{domain_tag}{evi_html}</div>
  </div>
  <div class="k-right">
    <div class="k-conf-num">{conf:.2f}</div>
    {_bar(conf)}
  </div>
</div>"""


def _chat_preview(turns: list[dict[str, Any]]) -> str:
    parts = ['<div class="k-chat">']
    for t in turns[:6]:
        role = t.get("role", "user")
        text = t.get("text", "")
        short = text[:180] + ("…" if len(text) > 180 else "")
        cls = "a" if role == "assistant" else "u"
        av = "🤖" if role == "assistant" else "👤"
        parts.append(f"""<div class="k-msg {cls}">
  <div class="k-av {cls}">{av}</div>
  <div><div class="k-role">{role}</div>
  <div class="k-bubble {cls}">{short}</div></div>
</div>""")
    parts.append("</div>")
    return "".join(parts)


def _pipeline_stages(done: bool = False) -> str:
    stages = ["Ingest", "Sparse Gate", "Applicability", "Score", "Calibrate"]
    parts = ['<div class="k-pipe">']
    for i, s in enumerate(stages):
        cls = "done" if done else ""
        parts.append(f'<span class="k-stage {cls}">{s}</span>')
        if i < len(stages) - 1:
            parts.append('<span class="k-arrow">›</span>')
    parts.append("</div>")
    return "".join(parts)


def _metrics(scores: list[dict[str, Any]]) -> str:
    applicable = [s for s in scores if s.get("applies")]
    abstained = sum(1 for s in applicable if s.get("abstained"))
    scored = len([s for s in applicable if not s.get("abstained") and s.get("score") is not None])
    turns = len({s["turn_id"] for s in scores})
    return f"""<div class="k-metrics">
  <div class="k-met"><div class="k-mv">{len(scores)}</div><div class="k-ml">Evaluations</div></div>
  <div class="k-met"><div class="k-mv">{len(applicable)}</div><div class="k-ml">Applicable</div></div>
  <div class="k-met"><div class="k-mv">{scored}</div><div class="k-ml">Scored</div></div>
  <div class="k-met"><div class="k-mv">{turns}</div><div class="k-ml">Turns</div></div>
</div>"""


def _turn_bubble(text: str, role: str) -> str:
    short = text[:220] + ("…" if len(text) > 220 else "")
    return f"""<div class="k-turn-bubble">
  <div class="k-turn-role">{role}</div>{short}
</div>"""


# ── API helpers ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=20, show_spinner=False)
def _health(url: str) -> dict[str, Any] | None:
    try:
        r = httpx.get(f"{url}/healthz", timeout=4.0)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


def _score_conv(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    r = httpx.post(f"{url}/score", json=payload, timeout=180.0)
    r.raise_for_status()
    return r.json()


def _build_payload(raw: str) -> dict[str, Any]:
    data = json.loads(raw)
    return data if "conversation" in data else {"conversation": data}


# ── Session state ─────────────────────────────────────────────────────────────
if "api_url" not in st.session_state:
    st.session_state.api_url = _API_DEFAULT
if "conv_json" not in st.session_state:
    st.session_state.conv_json = json.dumps(_SAMPLES["😤 Angry user"], indent=2)
if "result" not in st.session_state:
    st.session_state.result = None
if "conv_turns" not in st.session_state:
    st.session_state.conv_turns: dict[str, dict[str, Any]] = {}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Settings")
    st.session_state.api_url = st.text_input("API URL", value=st.session_state.api_url)
    show_na = st.checkbox("Show N/A facets", value=False)
    min_conf = st.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)
    top_n = st.slider("Facets shown per turn", 3, 30, 10)
    st.divider()
    if st.button("Check API health", use_container_width=True):
        _health.clear()
        h = _health(st.session_state.api_url)
        if h:
            st.success(f"✓ {h.get('n_facets')} facets · {h.get('backend')}")
        else:
            st.error("API unreachable")

# ── Header ────────────────────────────────────────────────────────────────────
health = _health(st.session_state.api_url)
connected = health is not None
if connected and health:
    badge_txt = f"● {health.get('n_facets')} facets · {health.get('backend')} backend"
    badge_cls = "live"
else:
    badge_txt = "○ API offline — run uvicorn kaleido.api:app"
    badge_cls = "dead"

st.markdown(f"""<div class="k-header">
  {_LOGO_SVG}
  <div class="k-title-wrap">
    <div class="k-title">Kaleido</div>
    <div class="k-sub">Facet-as-data conversation evaluation · 368 quality dimensions</div>
  </div>
  <span class="k-badge {badge_cls}">{badge_txt}</span>
</div>""", unsafe_allow_html=True)

# ── Main layout ───────────────────────────────────────────────────────────────
left, right = st.columns([2, 3], gap="large")

with left:
    st.markdown('<div class="k-label">Conversation input</div>', unsafe_allow_html=True)

    # Quick-load sample buttons
    c1, c2, c3 = st.columns(3)
    for col, label in zip([c1, c2, c3], list(_SAMPLES.keys())):
        if col.button(label, use_container_width=True):
            st.session_state.conv_json = json.dumps(_SAMPLES[label], indent=2)
            st.session_state.result = None
            st.session_state.conv_turns = {}
            st.rerun()

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    raw = st.text_area(
        "",
        key="conv_json",
        height=255,
        label_visibility="collapsed",
        help="Paste a Conversation JSON or ScoreRequest. Use the sample buttons above to get started.",
    )

    # Live chat preview
    try:
        parsed = json.loads(st.session_state.conv_json)
        conv_obj = parsed.get("conversation", parsed)
        turns_list: list[dict[str, Any]] = conv_obj.get("turns", [])
        if turns_list:
            st.markdown('<div class="k-label" style="margin-top:.9rem">Preview</div>', unsafe_allow_html=True)
            st.markdown(_chat_preview(turns_list), unsafe_allow_html=True)
            # Store for results display
            st.session_state.conv_turns = {t["turn_id"]: t for t in turns_list}
    except (json.JSONDecodeError, AttributeError, KeyError):
        pass

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    score_btn = st.button("▶  Score Conversation", use_container_width=True, type="primary")

# ── Results ───────────────────────────────────────────────────────────────────
with right:
    if score_btn:
        if not st.session_state.conv_json.strip():
            st.warning("Paste a conversation JSON first.")
        else:
            try:
                payload = _build_payload(st.session_state.conv_json)
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON — {e}")
                st.stop()

            with st.spinner("Running 5-stage evaluation pipeline…"):
                try:
                    st.session_state.result = _score_conv(st.session_state.api_url, payload)
                except httpx.HTTPStatusError as e:
                    st.error(f"API returned {e.response.status_code}: {e.response.text[:400]}")
                    st.stop()
                except Exception as e:
                    st.error(f"Cannot reach API — {e}\n\nStart with:\n```\nKALEIDO_BACKEND=stub KALEIDO_DATABASE_URL=sqlite+aiosqlite:///./kaleido.db uvicorn kaleido.api:app --reload\n```")
                    st.stop()

    result = st.session_state.result

    if result is None:
        st.markdown("""<div class="k-empty">
  <div class="k-empty-glyph">⬡</div>
  <div class="k-empty-t">Results appear here</div>
  <div class="k-empty-s">Load a sample conversation and click Score</div>
</div>""", unsafe_allow_html=True)

    else:
        scores: list[dict[str, Any]] = result.get("scores", [])

        # Pipeline done indicator
        st.markdown(_pipeline_stages(done=True), unsafe_allow_html=True)

        # Summary metrics
        st.markdown(_metrics(scores), unsafe_allow_html=True)

        if not scores:
            st.info("No applicable facets found for any turn.")
        else:
            # Group by turn, preserving order
            turns_map: dict[str, list[dict[str, Any]]] = {}
            for s in scores:
                turns_map.setdefault(s["turn_id"], []).append(s)

            for tid, tscores in turns_map.items():
                # Filter
                visible = [
                    s for s in tscores
                    if (show_na or s.get("applies", True))
                    and s.get("confidence", 0.0) >= min_conf
                ]
                if not visible:
                    continue

                # Sort by most extreme scores first (|score| desc, then conf desc)
                visible.sort(
                    key=lambda x: (abs(x.get("score") or 0), x.get("confidence", 0.0)),
                    reverse=True,
                )

                # Turn divider
                st.markdown(f"""<div class="k-tdiv">
  <span class="k-tlabel">Turn</span>
  <span class="k-tline"></span>
  <span class="k-tcount">{len(visible)} facets</span>
</div>""", unsafe_allow_html=True)

                # Show turn text as bubble if available
                turn_data = st.session_state.conv_turns.get(tid)
                if turn_data:
                    st.markdown(
                        _turn_bubble(turn_data.get("text", ""), turn_data.get("role", "")),
                        unsafe_allow_html=True,
                    )

                # Top N score cards
                for s in visible[:top_n]:
                    st.markdown(_score_card(s), unsafe_allow_html=True)

                # Remaining in expander
                if len(visible) > top_n:
                    with st.expander(f"Show remaining {len(visible) - top_n} facets"):
                        for s in visible[top_n:]:
                            st.markdown(_score_card(s), unsafe_allow_html=True)

            st.divider()
            with st.expander("Raw JSON response"):
                st.json(result)

# ── Features strip ────────────────────────────────────────────────────────────
st.markdown("""<div class="k-features">
  <div class="k-feat">
    <div class="k-feat-icon">⬡</div>
    <div class="k-feat-t">Facets as data</div>
    <div class="k-feat-d">Every quality metric is a database row with a name, definition, and scoring rubric.
    Adding a new metric is an INSERT. No code change, no redeploy, no branching — ever.</div>
  </div>
  <div class="k-feat">
    <div class="k-feat-icon">⚡</div>
    <div class="k-feat-t">Sparse activation</div>
    <div class="k-feat-d">A bi-encoder retrieval step fires only the ~15% of facets semantically
    relevant to each turn. At 5,000 facets the cost stays sub-linear via pgvector HNSW indexing.</div>
  </div>
  <div class="k-feat">
    <div class="k-feat-icon">🎯</div>
    <div class="k-feat-t">Calibrated confidence</div>
    <div class="k-feat-d">Three signals — logprob margin, self-consistency across samples, ordinal
    variance — are fused and temperature-scaled. Low-confidence scores route to a human review queue.</div>
  </div>
  <div class="k-feat">
    <div class="k-feat-icon">🔒</div>
    <div class="k-feat-t">Constrained decoding</div>
    <div class="k-feat-d">vLLM's guided_choice forces the model to emit only {−2,−1,0,+1,+2}.
    No free-text hallucination. No post-processing regex. The score is always a valid integer.</div>
  </div>
</div>""", unsafe_allow_html=True)
