"""
MyOura - Explore Tab Page
Guided sessions: Meditate, Breathe, Sleep, Learn
Physiological-state-aware session recommendations with post-session biometric impact.
"""
import streamlit as st
import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))


# ─────────────────────────────────────────────
# PALETTE (matches app.py slate-navy)
# ─────────────────────────────────────────────
_BG    = "#212638"
_CARD_BORDER = "#2A3050"
_TEXT  = "#DDE3F0"
_MUTED = "#9AAABE"

CATEGORY_COLORS = {
    "meditate": "#7B68EE",
    "breathe":  "#5BBFB5",
    "sleep":    "#4A90D9",
    "learn":    "#C8953A",
}

INTENT_BADGE_COLORS = {
    "awaken":           "#C8953A",
    "focus":            "#7B68EE",
    "relax":            "#5BBFB5",
    "reset":            "#E08060",
    "unwind_for_sleep": "#4A90D9",
    "education":        "#6A7A9A",
}

CATEGORY_ICONS = {
    "meditate": "◯",
    "breathe":  "∿",
    "sleep":    "☽",
    "learn":    "▶",
}

PROVIDER_BADGES = {
    "headspace": "Headspace",
    "oura":      "Oura",
}


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _badge(label: str, color: str) -> str:
    return (
        f'<span style="background:{color}22;color:{color};border:1px solid {color}55;'
        f'border-radius:20px;padding:2px 10px;font-size:0.68rem;font-weight:600;'
        f'letter-spacing:0.06em;margin:2px 2px;display:inline-block;">'
        f'{label.upper()}</span>'
    )


def _session_card(session: dict, score: float = None, reasons: list = None, impact: dict = None):
    """Render a single session card using Streamlit native widgets to avoid HTML rendering issues."""
    cat = session["category"]
    color = CATEGORY_COLORS.get(cat, "#5BBFB5")
    icon = CATEGORY_ICONS.get(cat, "•")
    provider = PROVIDER_BADGES.get(session["provider"], session["provider"])

    # ── Header row ──────────────────────────────────────────────
    st.markdown(
        f'<div style="background:{_BG};border:1px solid {_CARD_BORDER};'
        f'border-left:4px solid {color};border-radius:12px;'
        f'padding:1rem 1.1rem;margin:0.3rem 0;">'

        # category label
        f'<div style="font-size:0.6rem;color:{color};letter-spacing:0.14em;'
        f'text-transform:uppercase;font-weight:700;margin-bottom:4px;">'
        f'{icon}&nbsp;{cat.upper()}&nbsp;&nbsp;·&nbsp;&nbsp;{provider}</div>'

        # title
        f'<div style="font-size:1rem;font-weight:600;color:{_TEXT};margin-bottom:2px;">'
        f'{session["title"]}</div>'

        # duration
        f'<div style="font-size:0.72rem;color:{_MUTED};margin-bottom:6px;">'
        f'{session["duration_minutes"]} min</div>'

        # description
        f'<div style="font-size:0.78rem;color:#B0BECC;line-height:1.55;margin-bottom:8px;">'
        f'{session.get("description", "")}</div>',
        unsafe_allow_html=True,
    )

    # ── Intent badges ───────────────────────────────────────────
    intents = session.get("intents", [])
    if intents:
        badges_html = " ".join(
            _badge(i.replace("_", " "), INTENT_BADGE_COLORS.get(i, "#6A7A9A"))
            for i in intents
        )
        st.markdown(
            f'<div style="margin-bottom:8px;">{badges_html}</div>',
            unsafe_allow_html=True,
        )

    # ── Recommendation fit bar ──────────────────────────────────
    if score is not None:
        pct = int(score * 100)
        st.markdown(
            f'<div style="margin:4px 0 6px 0;">'
            f'<div style="font-size:0.6rem;color:{_MUTED};letter-spacing:0.1em;'
            f'text-transform:uppercase;margin-bottom:3px;">Recommendation fit</div>'
            f'<div style="background:#2E3650;border-radius:4px;height:4px;width:100%;">'
            f'<div style="background:{color};border-radius:4px;height:4px;width:{pct}%;"></div>'
            f'</div>'
            f'<div style="font-size:0.65rem;color:{color};margin-top:2px;">{pct}%</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Expected biometric impact ───────────────────────────────
    if impact:
        hrv_d   = impact.get("hrv_delta_pct", 0) or 0
        stress_d = impact.get("stress_delta", 0) or 0
        lat_d   = impact.get("sleep_latency_delta_min", 0) or 0
        conf    = impact.get("model_confidence", 0) or 0
        bits = []
        if hrv_d:
            bits.append(f'HRV <b style="color:{_TEXT};">{hrv_d * 100:+.0f}%</b>')
        if stress_d:
            bits.append(f'Stress <b style="color:{_TEXT};">{stress_d:+.0f} pts</b>')
        if lat_d:
            bits.append(f'Sleep onset <b style="color:{_TEXT};">{lat_d:+.0f} min</b>')
        if bits:
            st.markdown(
                f'<div style="font-size:0.7rem;color:{_MUTED};margin-bottom:4px;">'
                f'Expected: {" · ".join(bits)}'
                f'&nbsp;<span style="color:#555;">(confidence {conf:.0%})</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Why recommended ─────────────────────────────────────────
    if reasons:
        items = "".join(
            f'<li style="margin:2px 0;color:{_MUTED};">{r}</li>'
            for r in reasons[:2]
        )
        st.markdown(
            f'<ul style="margin:4px 0 0 0;padding-left:16px;font-size:0.72rem;">'
            f'{items}</ul>',
            unsafe_allow_html=True,
        )

    # Close the outer card div
    st.markdown("</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# PAGE RENDER
# ─────────────────────────────────────────────

def render():
    # ── Page header ─────────────────────────────────────────────
    st.markdown(
        f'<div style="margin-bottom:1rem;">'
        f'<div style="font-size:0.7rem;color:#5BBFB5;letter-spacing:0.15em;'
        f'text-transform:uppercase;font-weight:700;">MyOura</div>'
        f'<div style="font-size:1.8rem;font-weight:700;color:{_TEXT};">Explore</div>'
        f'<div style="font-size:0.85rem;color:{_MUTED};">'
        f'Guided sessions personalised to your physiological state</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Load catalog ─────────────────────────────────────────────
    try:
        from models.explore.explore_catalog import (
            EXPLORE_CATALOG, CATALOG_BY_CATEGORY, ExploreCategory, SessionIntent,
            recommend_sessions, estimate_post_session_impact,
        )
    except Exception as e:
        st.error(f"Could not load Explore catalog: {e}")
        st.info("Ensure the project root is in sys.path and models/explore/explore_catalog.py exists.")
        return

    # ── Inline filter controls (no sidebar conflict) ─────────────
    user_physio = {
        "hrv_pct_change_7d":      -0.12,
        "sleep_debt_7d":           2.1,
        "readiness_ema":           74.0,
        "sleep_score_ema":         76.0,
        "avg_stress_7d":           58.0,
        "avg_mindful_minutes_7d":  5.0,
        "time_of_day":             "evening",
    }

    with st.expander("Your physiological state & filters", expanded=False):
        fa, fb, fc, fd = st.columns(4)
        fa.metric("HRV trend",  "−12%")
        fb.metric("Sleep debt", "2.1 h")
        fc.metric("Readiness",  "74/100")
        fd.metric("Stress",     "58/100")

        fc2, fd2 = st.columns(2)
        with fc2:
            time_of_day = st.selectbox(
                "Time of day",
                ["morning", "afternoon", "evening", "night"],
                index=2,
                key="explore_time_of_day",
            )
        with fd2:
            max_duration = st.slider(
                "Max duration (min)", 2, 60, 30, key="explore_max_dur"
            )
        user_physio["time_of_day"] = time_of_day

    # ── Category tabs ─────────────────────────────────────────────
    tabs = st.tabs(["⊙ For You", "◯ Meditate", "∿ Breathe", "☽ Sleep", "▶ Learn"])

    # ── FOR YOU ──────────────────────────────────────────────────
    with tabs[0]:
        st.markdown(
            f'<div style="font-size:0.78rem;color:{_MUTED};margin-bottom:0.8rem;">'
            f'Ranked by HRV trend · sleep debt · stress level · time of day</div>',
            unsafe_allow_html=True,
        )
        recs = recommend_sessions(user_physio=user_physio, top_k=6, max_duration_minutes=max_duration)
        if not recs:
            st.info("No sessions match the current filters.")
        for rec in recs:
            imp = estimate_post_session_impact(rec.session)
            _session_card(
                session=_session_dict(rec.session),
                score=rec.score,
                reasons=rec.reasons,
                impact=_impact_dict(imp),
            )

    # ── MEDITATE ─────────────────────────────────────────────────
    with tabs[1]:
        _render_category_tab(
            ExploreCategory.MEDITATE, user_physio, max_duration,
            intent_options=["all", "awaken", "focus", "relax", "reset", "unwind_for_sleep"],
        )

    # ── BREATHE ──────────────────────────────────────────────────
    with tabs[2]:
        _render_category_tab(
            ExploreCategory.BREATHE, user_physio, max_duration,
            intent_options=["all", "awaken", "reset", "unwind_for_sleep"],
        )

    # ── SLEEP ────────────────────────────────────────────────────
    with tabs[3]:
        _render_sleep_tab(user_physio, max_duration)

    # ── LEARN ────────────────────────────────────────────────────
    with tabs[4]:
        _render_learn_tab(CATALOG_BY_CATEGORY)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def _session_dict(session) -> dict:
    return {
        "session_id":       session.session_id,
        "title":            session.title,
        "category":         session.category.value,
        "session_type":     session.session_type.value,
        "duration_minutes": session.duration_minutes,
        "provider":         session.provider.value,
        "intents":          [i.value for i in session.intents],
        "description":      session.description,
    }


def _impact_dict(impact) -> dict:
    return {
        "hrv_delta_pct":           impact.expected_hrv_delta_pct,
        "stress_delta":            impact.expected_stress_delta,
        "sleep_latency_delta_min": impact.expected_sleep_latency_delta_min,
        "model_confidence":        impact.confidence,
    }


def _render_category_tab(category, user_physio: dict, max_duration: int, intent_options: list):
    from models.explore.explore_catalog import SessionIntent, recommend_sessions, estimate_post_session_impact

    col1, col2 = st.columns([3, 1])
    with col1:
        intent_label = st.selectbox(
            "Filter by intent", intent_options,
            key=f"intent_{category.value}",
            format_func=lambda x: x.replace("_", " ").title() if x != "all" else "All",
        )
    with col2:
        sort_by = st.selectbox("Sort", ["Recommended", "Shortest", "Longest"],
                               key=f"sort_{category.value}")

    intent_enum = None if intent_label == "all" else SessionIntent(intent_label)
    sessions = recommend_sessions(
        user_physio=user_physio, category=category,
        intent_filter=intent_enum, top_k=50, max_duration_minutes=max_duration,
    )
    if sort_by == "Shortest":
        sessions = sorted(sessions, key=lambda r: r.session.duration_minutes)
    elif sort_by == "Longest":
        sessions = sorted(sessions, key=lambda r: r.session.duration_minutes, reverse=True)

    st.markdown(f"**{len(sessions)} sessions**")
    for rec in sessions:
        imp = estimate_post_session_impact(rec.session)
        _session_card(
            session=_session_dict(rec.session),
            score=rec.score if sort_by == "Recommended" else None,
            impact=_impact_dict(imp),
        )


def _render_sleep_tab(user_physio: dict, max_duration: int):
    from models.explore.explore_catalog import (
        ExploreCategory, SessionType, recommend_sessions, estimate_post_session_impact,
    )
    sub = st.radio("Type", ["All", "Meditations", "Stories"],
                   horizontal=True, key="sleep_type")
    sessions = recommend_sessions(
        user_physio=user_physio, category=ExploreCategory.SLEEP,
        top_k=50, max_duration_minutes=max_duration,
    )
    if sub == "Meditations":
        sessions = [r for r in sessions if r.session.session_type == SessionType.SLEEP_MEDITATION]
    elif sub == "Stories":
        sessions = [r for r in sessions if r.session.session_type == SessionType.SLEEP_STORY]

    st.markdown(f"**{len(sessions)} sleep sessions**")
    for rec in sessions:
        imp = estimate_post_session_impact(rec.session)
        _session_card(session=_session_dict(rec.session), score=rec.score, impact=_impact_dict(imp))


def _render_learn_tab(catalog_by_category: dict):
    from models.explore.explore_catalog import ExploreCategory

    sessions = catalog_by_category.get(ExploreCategory.LEARN, [])
    st.markdown(
        f'<div style="font-size:0.78rem;color:{_MUTED};margin-bottom:0.8rem;">'
        f'Short 1-minute video explainers for each Oura score.</div>',
        unsafe_allow_html=True,
    )
    color = CATEGORY_COLORS["learn"]
    for s in sessions:
        st.markdown(
            f'<div style="background:{_BG};border:1px solid {_CARD_BORDER};'
            f'border-left:4px solid {color};border-radius:12px;'
            f'padding:1rem 1.1rem;margin:0.3rem 0;">'
            f'<div style="font-size:0.6rem;color:{color};letter-spacing:0.14em;'
            f'text-transform:uppercase;font-weight:700;margin-bottom:4px;">'
            f'▶ VIDEO · {s.duration_minutes} min</div>'
            f'<div style="font-size:1rem;font-weight:600;color:{_TEXT};">{s.title}</div>'
            f'<div style="font-size:0.78rem;color:#B0BECC;margin-top:6px;">{s.description}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────
# STANDALONE ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    st.set_page_config(
        page_title="MyOura Explore",
        page_icon="⊙",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .stApp { background-color: #1A1F2E; color: #DDE3F0; }
    </style>
    """, unsafe_allow_html=True)
    render()
