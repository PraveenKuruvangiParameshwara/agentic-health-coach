"""
MyOura - Health Intelligence Platform
Oura-inspired dark dashboard — enriched with comprehensive health data and charts
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta, date
import random

st.set_page_config(
    page_title="MyOura",
    page_icon="⊙",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Backgrounds — slate-navy palette, readable contrast ── */
.stApp { background-color: #1A1F2E; color: #DDE3F0; }
[data-testid="stSidebar"] { background-color: #151929; border-right: 1px solid #2A3050; }
[data-testid="stSidebar"] .stRadio label { color: #8DA0BF !important; font-size: 0.85rem; padding: 4px 0; }
[data-testid="stSidebar"] .stRadio label:hover { color: #5BBFB5 !important; }

/* ── Score card ── */
.score-card {
    background: #212638; border: 1px solid #2A3050; border-radius: 16px;
    padding: 1.3rem 1.2rem; margin: 0.3rem 0;
}
.score-label  { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.12em; color: #9AAABE; text-transform: uppercase; margin-bottom: 4px; }
.score-status { font-size: 0.62rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; margin-bottom: 8px; }
.score-value  { font-size: 2.8rem; font-weight: 700; line-height: 1; color: #EEF2FF; margin-bottom: 10px; }
.score-bar-bg { background: #2E3650; border-radius: 4px; height: 5px; width: 100%; margin-top: 6px; }
.score-bar-fill { height: 5px; border-radius: 4px; }

/* ── Metric pill ── */
.metric-pill {
    background: #212638; border: 1px solid #2A3050; border-radius: 10px;
    padding: 0.75rem 1rem; margin: 0.2rem 0;
    display: flex; justify-content: space-between; align-items: center;
}
.metric-pill-label { font-size: 0.78rem; color: #9AAABE; }
.metric-pill-value { font-size: 1.15rem; font-weight: 600; color: #EEF2FF; }

/* ── Insight card ── */
.insight-card { background: #212638; border: 1px solid #2A3050; border-radius: 14px; padding: 1rem 1.1rem; margin: 0.4rem 0; }
.insight-tag  { font-size: 0.62rem; font-weight: 700; letter-spacing: 0.15em; text-transform: uppercase; color: #5BBFB5; margin-bottom: 6px; }
.insight-title { font-size: 0.95rem; font-weight: 600; color: #EEF2FF; margin-bottom: 4px; }
.insight-body { font-size: 0.8rem; color: #B0BECC; line-height: 1.6; }

/* ── Stat block ── */
.stat-block { background: #212638; border: 1px solid #2A3050; border-radius: 12px; padding: 1rem; text-align: center; }
.stat-block-val { font-size: 1.5rem; font-weight: 700; color: #EEF2FF; }
.stat-block-lbl { font-size: 0.66rem; color: #9AAABE; letter-spacing: 0.1em; text-transform: uppercase; margin-top: 4px; }
.stat-block-sub { font-size: 0.7rem; color: #5BBFB5; margin-top: 3px; }

/* ── Chat bubbles ── */
.chat-user { background: #272E46; border-radius: 12px 12px 4px 12px; padding: 0.8rem 1rem; margin: 0.4rem 0; font-size: 0.88rem; color: #DDE3F0; }
.chat-ai { background: #1E2438; border: 1px solid #2A3050; border-radius: 12px 12px 12px 4px; padding: 0.8rem 1rem; margin: 0.4rem 0; font-size: 0.88rem; color: #DDE3F0; }

/* ── Section header ── */
.section-header { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase; color: #7A90B0; margin: 1.2rem 0 0.6rem 0; border-bottom: 1px solid #2A3050; padding-bottom: 4px; }

/* ── Buttons ── */
.stButton > button { background: #212638; color: #C8D4E8; border: 1px solid #2A3050; border-radius: 8px; font-size: 0.78rem; font-weight: 500; padding: 0.4rem 0.8rem; transition: all 0.2s; }
.stButton > button:hover { border-color: #5BBFB5; color: #5BBFB5; }

/* ── Deltas ── */
.delta-up   { color: #5BBFB5; font-size: 0.7rem; font-weight: 600; }
.delta-down { color: #E07070; font-size: 0.7rem; font-weight: 600; }

/* ── Streamlit native widgets on dark bg ── */
div[data-testid="stDataFrame"] { background: #212638; border-radius: 10px; }
.stSelectbox > div > div { background: #212638; color: #DDE3F0; border-color: #2A3050; }
.stSlider > div { color: #DDE3F0; }

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)


# ── COLOUR PALETTE ────────────────────────────────────────────────────────────
C_TEAL   = "#5BBFB5"
C_BLUE   = "#4A90D9"
C_AMBER  = "#C8953A"
C_RED    = "#E07070"
C_PURPLE = "#9B7ECC"
C_MUTED  = "#9AAABE"      # readable on the new slate bg
C_BG     = "#1A1F2E"      # main page background
C_CARD   = "#212638"      # card/panel background
C_BORDER = "#2A3050"      # border colour

PLOTLY_BASE = dict(
    paper_bgcolor=C_BG, plot_bgcolor="#1E2338",
    font=dict(color=C_MUTED, family="Inter", size=11),
    margin=dict(l=0, r=0, t=28, b=0),
    xaxis=dict(gridcolor=C_BORDER, zeroline=False),
    yaxis=dict(gridcolor=C_BORDER, zeroline=False),
)

USER_NAMES = {
    "user_001": "Sarah K.", "user_002": "James M.",
    "user_003": "Priya S.", "user_004": "David R.", "user_005": "Emma L.",
}

USER_PROFILES = {
    "user_001": {"age": 32, "sex": "female", "chronotype": "evening", "goal": "Sleep Quality",    "rhr_base": 57, "hrv_base": 52},
    "user_002": {"age": 41, "sex": "male",   "chronotype": "morning", "goal": "Fitness",          "rhr_base": 53, "hrv_base": 44},
    "user_003": {"age": 28, "sex": "female", "chronotype": "morning", "goal": "Stress Reduction", "rhr_base": 62, "hrv_base": 58},
    "user_004": {"age": 55, "sex": "male",   "chronotype": "morning", "goal": "Longevity",        "rhr_base": 60, "hrv_base": 38},
    "user_005": {"age": 35, "sex": "female", "chronotype": "evening", "goal": "Heart Health",     "rhr_base": 59, "hrv_base": 48},
}


# ── HELPERS ───────────────────────────────────────────────────────────────────
def status_info(score):
    if score >= 85: return "Thriving",      C_TEAL
    if score >= 70: return "Optimal",       C_BLUE
    if score >= 50: return "Needs Care",    C_AMBER
    return "Concerning", C_RED


def pct_delta(a, b):
    """% change from b to a"""
    return (a - b) / max(1, abs(b)) * 100


# ── MOCK DATA ─────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def generate_mock_30d_data(user_id: str):
    rng = np.random.default_rng(hash(user_id) % 2**32)
    p = USER_PROFILES[user_id]
    n = 31
    dates = [date.today() - timedelta(days=i) for i in range(n - 1, -1, -1)]

    # Base signals with realistic autocorrelation
    sleep_base  = rng.uniform(66, 84)
    hrv_base    = float(p["hrv_base"]) + rng.uniform(-4, 4)
    rhr_base    = float(p["rhr_base"]) + rng.uniform(-3, 3)
    steps_base  = rng.integers(6500, 10500)

    ar_noise = lambda std: np.cumsum(rng.normal(0, std, n)) * 0.25

    sleep_scores = np.clip(sleep_base + ar_noise(2.5) + rng.normal(0, 4, n), 40, 100)
    hrv          = np.clip(hrv_base + np.sin(np.linspace(0, 3 * np.pi, n)) * 7 + rng.normal(0, 2.5, n), 18, 105)
    readiness    = np.clip((sleep_scores * 0.45 + hrv * 0.55) + rng.normal(0, 3, n), 40, 100)
    rhr          = np.clip(rhr_base - hrv / 60 * 4 + rng.normal(0, 1.5, n), 42, 85)
    stress       = np.clip(100 - readiness * 0.7 + rng.normal(0, 8, n), 5, 95)
    steps        = np.clip(
        steps_base + rng.normal(0, 1200, n)
        + np.array([1600 if d.weekday() >= 5 else -400 if d.weekday() == 4 else 0 for d in dates]),
        300, 22000
    ).astype(int)
    active_cal   = np.clip(steps * 0.042 + rng.normal(0, 25, n), 0, 900).round(0)
    deep_min     = np.clip(rng.normal(82, 18, n), 30, 150).round(0)
    rem_min      = np.clip(rng.normal(96, 18, n), 40, 150).round(0)
    light_min    = np.clip(rng.normal(180, 25, n), 80, 260).round(0)
    awake_min    = np.clip(rng.normal(22, 8, n), 5, 60).round(0)
    efficiency   = np.clip(1 - awake_min / (deep_min + rem_min + light_min + awake_min), 0.70, 0.99)
    latency_min  = np.clip(rng.normal(14, 6, n), 3, 45).round(0)
    spo2         = np.clip(rng.normal(97.5, 0.6, n), 94.0, 100.0).round(1)
    rr           = np.clip(rng.normal(14.2, 0.8, n), 11.0, 18.0).round(1)
    temp_delta   = rng.normal(0, 0.13, n).round(2)
    mindful_min  = np.clip(rng.normal(12, 7, n), 0, 45).round(0)
    bedtime_h    = np.clip(rng.normal(23.1, 0.4, n), 21.5, 25.5).round(2)  # decimal hour (>24 = next day)
    weight_kg    = np.clip(rng.normal(72, 0.3, n), 55, 120).round(1)

    return pd.DataFrame({
        "date":             dates,
        "sleep_score":      sleep_scores.round(0).astype(int),
        "hrv_rmssd":        hrv.round(1),
        "readiness_score":  readiness.round(0).astype(int),
        "resting_hr":       rhr.round(1),
        "stress_score":     stress.round(0).astype(int),
        "steps":            steps,
        "active_calories":  active_cal,
        "deep_minutes":     deep_min,
        "rem_minutes":      rem_min,
        "light_minutes":    light_min,
        "awake_minutes":    awake_min,
        "sleep_efficiency": efficiency.round(3),
        "sleep_latency":    latency_min,
        "spo2":             spo2,
        "respiratory_rate": rr,
        "temperature_delta": temp_delta,
        "mindful_minutes":  mindful_min,
        "bedtime_hour":     bedtime_h,
        "weight_kg":        weight_kg,
    })


def get_today(df):
    t = df.iloc[-1]
    return {k: t[k] for k in df.columns if k != "date"}


@st.cache_data(ttl=300)
def generate_workout_log(user_id: str):
    rng = np.random.default_rng((hash(user_id) + 99) % 2**32)
    types  = ["Running", "Strength", "Cycling", "Walking", "Yoga", "HIIT", "Swimming"]
    colors = [C_BLUE, C_TEAL, C_PURPLE, C_MUTED, C_AMBER, C_RED, C_BLUE]
    rows = []
    d = date.today()
    for _ in range(12):
        d -= timedelta(days=int(rng.integers(1, 4)))
        wt = rng.choice(types)
        dur = int(rng.integers(20, 70))
        cal = int(dur * rng.uniform(5.5, 11))
        hr_avg = int(rng.integers(110, 165))
        rows.append({"date": d, "type": wt, "duration_min": dur,
                     "calories": cal, "avg_hr": hr_avg, "hr_zone": _get_hr_zone(hr_avg)})
    return pd.DataFrame(rows)


def _get_hr_zone(hr):
    if hr < 115: return "Zone 1"
    if hr < 135: return "Zone 2"
    if hr < 152: return "Zone 3"
    if hr < 168: return "Zone 4"
    return "Zone 5"


# ── COMPONENT BUILDERS ────────────────────────────────────────────────────────
def score_card(label, value, low, high, status_label, color, unit="", sub="", display=None):
    """display overrides what's shown in the big number when you want +/- formatting
    but still need a numeric value for the progress bar calculation."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = low
    pct = min(100, max(0, (numeric - low) / max(1e-9, high - low) * 100))
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    shown = display if display is not None else value
    sub_html = f'<div style="font-size:0.65rem;color:{C_MUTED};margin-top:5px">{sub}</div>' if sub else ""
    st.markdown(f"""
    <div class="score-card">
        <div class="score-label">{label}</div>
        <div class="score-status" style="color:{color}">{status_label}</div>
        <div class="score-value">{shown}<span style="font-size:0.95rem;font-weight:400;color:{C_MUTED}">{unit}</span></div>
        <div class="score-bar-bg">
            <div class="score-bar-fill" style="width:{pct}%;background:linear-gradient(90deg,rgba({r},{g},{b},0.5),{color})"></div>
        </div>
        <div style="display:flex;justify-content:space-between;margin-top:4px;font-size:0.62rem;color:{C_MUTED}">
            <span>{low}</span><span>{high}</span>
        </div>
        {sub_html}
    </div>""", unsafe_allow_html=True)


def metric_row(icon, label, value, delta="", delta_up=True):
    dhtml = ""
    if delta:
        cls = "delta-up" if delta_up else "delta-down"
        arrow = "▲" if delta_up else "▼"
        dhtml = f'<span class="{cls}">{arrow} {delta}</span>'
    st.markdown(f"""
    <div class="metric-pill">
        <span style="color:{C_MUTED};font-size:0.8rem">{icon}&nbsp;&nbsp;{label}</span>
        <span class="metric-pill-value">{value} {dhtml}</span>
    </div>""", unsafe_allow_html=True)


def stat_block(val, label, sub=""):
    st.markdown(f"""
    <div class="stat-block">
        <div class="stat-block-val">{val}</div>
        <div class="stat-block-lbl">{label}</div>
        {'<div class="stat-block-sub">' + sub + '</div>' if sub else ''}
    </div>""", unsafe_allow_html=True)


def line_chart(df, cols, height=260, yrange=None, show_baseline=None):
    fig = go.Figure()
    for col, color, name in cols:
        r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
        fig.add_trace(go.Scatter(
            x=df["date"], y=df[col], name=name,
            line=dict(color=color, width=2),
            fill="tozeroy", fillcolor=f"rgba({r},{g},{b},0.07)",
            mode="lines", hovertemplate=f"<b>{name}</b>: %{{y:.1f}}<extra></extra>",
        ))
    if show_baseline:
        bval, blabel, bcolor = show_baseline
        fig.add_hline(y=bval, line_dash="dot", line_color=bcolor,
                      annotation_text=blabel, annotation_font_color=bcolor,
                      annotation_font_size=10)
    layout = {**PLOTLY_BASE, "height": height,
              "legend": dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10))}
    if yrange:
        layout["yaxis"] = {**layout.get("yaxis", {}), "range": yrange, "gridcolor": C_BORDER}
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def bar_chart(x, y, color_list=None, height=240, goal_line=None, xlabel="", ylabel="", h_orient=False):
    if h_orient:
        fig = go.Figure(go.Bar(y=x, x=y, orientation="h",
                               marker_color=color_list or C_BLUE,
                               hovertemplate="%{y}: <b>%{x:.1f}</b><extra></extra>"))
        fig.update_layout(**{**PLOTLY_BASE, "height": height, "showlegend": False,
                             "xaxis": dict(title=xlabel, gridcolor=C_BORDER, zeroline=False)})
    else:
        fig = go.Figure(go.Bar(x=x, y=y,
                               marker_color=color_list or [C_BLUE] * len(x),
                               hovertemplate="%{x|%b %d}: <b>%{y:,}</b><extra></extra>"))
        if goal_line:
            fig.add_hline(y=goal_line[0], line_dash="dot", line_color=C_MUTED,
                          annotation_text=goal_line[1], annotation_font_color=C_MUTED)
        fig.update_layout(**{**PLOTLY_BASE, "height": height, "showlegend": False})
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def hrv_band_chart(df, baseline, height=240):
    """HRV with ±10% baseline bands"""
    upper = baseline * 1.10
    lower = baseline * 0.90
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(df["date"]) + list(df["date"])[::-1],
        y=[upper]*len(df) + [lower]*len(df),
        fill="toself", fillcolor="rgba(91,191,181,0.07)",
        line=dict(width=0), showlegend=True, name="±10% baseline band"
    ))
    fig.add_hline(y=baseline, line_dash="dot", line_color=C_TEAL,
                  annotation_text=f"30d baseline {baseline:.0f}ms", annotation_font_color=C_TEAL,
                  annotation_font_size=10)
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["hrv_rmssd"], name="HRV (ms)",
        line=dict(color=C_BLUE, width=2),
        mode="lines+markers",
        marker=dict(size=4, color=[C_RED if v < lower else C_TEAL if v > upper else C_BLUE
                                   for v in df["hrv_rmssd"]]),
        hovertemplate="<b>HRV</b>: %{y:.1f} ms<extra></extra>",
    ))
    fig.update_layout(**{**PLOTLY_BASE, "height": height,
                         "legend": dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10))})
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def sleep_stage_bar(df, height=220):
    """Stacked sleep stage chart"""
    fig = go.Figure()
    for col, name, color in [
        ("deep_minutes",  "Deep",  "#3A6EA8"),
        ("rem_minutes",   "REM",   "#5BBFB5"),
        ("light_minutes", "Light", "#2C3E5A"),
        ("awake_minutes", "Awake", "#4A4E5E"),
    ]:
        fig.add_trace(go.Bar(
            x=df["date"].tail(14), y=df[col].tail(14), name=name,
            marker_color=color,
            hovertemplate=f"<b>{name}</b>: %{{y:.0f}} min<extra></extra>",
        ))
    fig.update_layout(**{**PLOTLY_BASE, "height": height, "barmode": "stack",
                         "legend": dict(bgcolor="rgba(0,0,0,0)", orientation="h",
                                        yanchor="bottom", y=1.02, font=dict(size=10))})
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def gauge_chart(value, max_val, color, title, height=180):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        gauge=dict(
            axis=dict(range=[0, max_val], tickcolor=C_MUTED, tickfont=dict(size=9)),
            bar=dict(color=color, thickness=0.6),
            bgcolor="#181C27", borderwidth=0,
            steps=[
                dict(range=[0, max_val * 0.4], color="#1A1E2A"),
                dict(range=[max_val * 0.4, max_val * 0.7], color="#1E2334"),
                dict(range=[max_val * 0.7, max_val], color="#1E2A34"),
            ],
        ),
        number=dict(font=dict(color="#E0E4EF", size=28, family="Inter")),
        title=dict(text=title, font=dict(color=C_MUTED, size=10, family="Inter")),
    ))
    fig.update_layout(paper_bgcolor=C_BG, height=height, margin=dict(l=20, r=20, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1rem 0 0.5rem 0">
        <div style="font-size:1.3rem;font-weight:700;letter-spacing:0.08em;color:#E0E4EF">⊙ MYOURA</div>
        <div style="font-size:0.7rem;color:#8892AA;letter-spacing:0.1em;margin-top:2px">HEALTH INTELLIGENCE</div>
    </div>""", unsafe_allow_html=True)
    st.divider()

    user_id = st.selectbox(
        "Member",
        ["user_001", "user_002", "user_003", "user_004", "user_005"],
        format_func=lambda x: USER_NAMES[x],
    )
    prof = USER_PROFILES[user_id]

    st.markdown(f"""
    <div style="background:#181C27;border:1px solid #1E2130;border-radius:10px;padding:0.8rem;margin:0.5rem 0;">
        <div style="font-size:0.7rem;color:#8892AA;">Age {prof['age']} · {prof['sex'].capitalize()}</div>
        <div style="font-size:0.7rem;color:#8892AA;">{prof['chronotype'].capitalize()} chronotype</div>
        <div style="font-size:0.72rem;color:#5BBFB5;margin-top:4px;">Goal: {prof['goal']}</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["Today", "Vitals", "Sleep", "Activity", "Stress", "AI Coach", "Explore", "Evaluation"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("<div style='font-size:0.62rem;color:#8892AA;line-height:1.9'>"
                "LangGraph · RAG · ChromaDB<br>Databricks Unity Catalog<br>"
                "GPT-4o · Embeddings · GBR<br>© 2025 MyOura</div>", unsafe_allow_html=True)


df       = generate_mock_30d_data(user_id)
today    = get_today(df)
workouts = generate_workout_log(user_id)
hrv30    = float(df["hrv_rmssd"].mean())
sleep7   = float(df["sleep_score"].tail(7).mean())
steps7   = float(df["steps"].tail(7).mean())
stress7  = float(df["stress_score"].tail(7).mean())
mindful_7d = int(df["mindful_minutes"].tail(7).sum())
sleep_debt_7d = max(0.0, 7 * 7.5 - df["deep_minutes"].tail(7).sum() / 60
                    - df["rem_minutes"].tail(7).sum() / 60
                    - df["light_minutes"].tail(7).sum() / 60)


# ═══════════════════════════════════════════════════════════════
# TODAY
# ═══════════════════════════════════════════════════════════════
if page == "Today":
    r_label, r_color = status_info(int(today["readiness_score"]))

    st.markdown(
        f"<div style='font-size:0.7rem;color:{C_MUTED};letter-spacing:0.12em;text-transform:uppercase'>"
        f"{date.today().strftime('%A, %B %d')}</div>", unsafe_allow_html=True)

    headline = (
        "Go get 'em!" if today["readiness_score"] >= 85 else
        "A solid day ahead." if today["readiness_score"] >= 70 else
        "Take it easy today." if today["readiness_score"] >= 50 else
        "Rest is your priority."
    )
    body = (
        "Your body is fully recovered. Green light for high-intensity training." if today["readiness_score"] >= 85 else
        "Good recovery. Moderate to vigorous activity is appropriate." if today["readiness_score"] >= 70 else
        "Elevated stress signals. Choose lighter movement and prioritise sleep tonight." if today["readiness_score"] >= 50 else
        "High physiological stress. Prioritise rest, hydration, and sleep over training."
    )
    st.markdown(f"""
    <div style="background:#181C27;border:1px solid {C_BORDER};border-left:3px solid {r_color};
                border-radius:16px;padding:1.4rem 1.6rem;margin:0.6rem 0 1rem 0">
        <div style="font-size:0.62rem;font-weight:700;letter-spacing:0.15em;text-transform:uppercase;color:{r_color}">{r_label}</div>
        <div style="font-size:1.5rem;font-weight:700;color:#E0E4EF;margin:0.35rem 0 0.25rem 0">{headline}</div>
        <div style="font-size:0.8rem;color:{C_MUTED};line-height:1.55">{body}</div>
    </div>""", unsafe_allow_html=True)

    # ── 4 score cards ────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        lbl, clr = status_info(int(today["readiness_score"]))
        score_card("Readiness", int(today["readiness_score"]), 40, 100, lbl, clr,
                   sub=f"7d avg: {df['readiness_score'].tail(7).mean():.0f}")
    with c2:
        lbl, clr = status_info(int(today["sleep_score"]))
        score_card("Sleep", int(today["sleep_score"]), 40, 100, lbl, clr,
                   sub=f"7d avg: {sleep7:.0f}")
    with c3:
        hrv_lbl = "Above Baseline" if today["hrv_rmssd"] >= hrv30 else "Below Baseline"
        hrv_clr = C_TEAL if today["hrv_rmssd"] >= hrv30 else C_AMBER
        score_card("HRV", int(today["hrv_rmssd"]), 20, 100, hrv_lbl, hrv_clr, " ms",
                   sub=f"30d baseline: {hrv30:.0f} ms")
    with c4:
        goal_steps = 8500
        lbl = "Goal Reached" if today["steps"] >= goal_steps else "In Progress"
        clr = C_TEAL if today["steps"] >= goal_steps else C_AMBER
        score_card("Steps", int(today["steps"]), 0, goal_steps, lbl, clr,
                   sub=f"7d avg: {steps7:,.0f}")

    # ── Stats strip ──────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Today at a Glance</div>", unsafe_allow_html=True)
    s1, s2, s3, s4, s5, s6 = st.columns(6)
    with s1: stat_block(f"{today['resting_hr']:.0f}", "Resting HR", "bpm")
    with s2: stat_block(f"{today['spo2']:.1f}%", "SpO₂", "blood oxygen")
    with s3: stat_block(f"{today['sleep_efficiency']*100:.0f}%", "Sleep Efficiency", f"{today['sleep_latency']:.0f}min latency")
    with s4: stat_block(f"{today['temperature_delta']:+.2f}°C", "Temp Delta", "vs baseline")
    with s5: stat_block(f"{today['respiratory_rate']:.1f}", "Resp Rate", "breaths/min")
    with s6: stat_block(f"{today['mindful_minutes']:.0f}min", "Mindful", "today")

    # ── 30-day trends ────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>30-Day Trends</div>", unsafe_allow_html=True)
    col_l, col_r = st.columns(2)
    with col_l:
        line_chart(df, [
            ("readiness_score", C_TEAL, "Readiness"),
            ("sleep_score",     C_BLUE, "Sleep"),
        ], height=210, yrange=[30, 105])
    with col_r:
        line_chart(df, [
            ("hrv_rmssd",   C_BLUE,  "HRV (ms)"),
            ("stress_score", C_AMBER, "Stress"),
        ], height=210, show_baseline=(hrv30, f"HRV baseline {hrv30:.0f}ms", C_MUTED))

    # ── Sleep debt indicator ──────────────────────────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("<div class='section-header'>Sleep Debt (7d)</div>", unsafe_allow_html=True)
        debt_clr = C_TEAL if sleep_debt_7d < 1 else C_AMBER if sleep_debt_7d < 3 else C_RED
        debt_lbl = "Low" if sleep_debt_7d < 1 else "Moderate" if sleep_debt_7d < 3 else "High"
        st.markdown(f"""
        <div class="score-card">
            <div class="score-status" style="color:{debt_clr}">{debt_lbl} Sleep Debt</div>
            <div class="score-value" style="font-size:2.2rem">{sleep_debt_7d:.1f}
                <span style="font-size:0.9rem;color:{C_MUTED}">h</span>
            </div>
            <div style="font-size:0.75rem;color:{C_MUTED};margin-top:4px">
                Accumulated over last 7 nights vs 7.5h/night target.
                {'Fully recovered.' if sleep_debt_7d < 1 else
                 'Catch up with 30min extra this weekend.' if sleep_debt_7d < 3 else
                 'High debt — prioritise 8+ hour nights until below 1h.'}
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col_b:
        st.markdown("<div class='section-header'>Temperature Signal</div>", unsafe_allow_html=True)
        temp = float(today["temperature_delta"])
        t_clr = C_RED if abs(temp) > 0.4 else C_AMBER if abs(temp) > 0.2 else C_TEAL
        t_lbl = "Elevated — monitor" if temp > 0.4 else "Slightly warm" if temp > 0.2 else "Below baseline" if temp < -0.2 else "Normal"
        st.markdown(f"""
        <div class="score-card">
            <div class="score-status" style="color:{t_clr}">{t_lbl}</div>
            <div class="score-value" style="font-size:2.2rem">{temp:+.2f}
                <span style="font-size:0.9rem;color:{C_MUTED}">°C</span>
            </div>
            <div style="font-size:0.75rem;color:{C_MUTED};margin-top:4px">
                {'Elevated skin temp can signal illness onset 1-2 days early. Rest and monitor.' if temp > 0.4 else
                 'Slight elevation — may reflect exercise load or mild stress.' if temp > 0.2 else
                 'Typical fluctuation within normal baseline range.'}
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Insights ──────────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Personalised Insights</div>", unsafe_allow_html=True)
    hrv_delta_pct = pct_delta(today["hrv_rmssd"], hrv30)
    insights = [
        ("Sleep Recovery", "💤",
         f"Sleep score {int(today['sleep_score'])}/100 — efficiency {today['sleep_efficiency']*100:.0f}%. "
         f"{'Deep sleep looks healthy at ' + str(int(today['deep_minutes'])) + 'min.' if today['deep_minutes'] >= 80 else 'Deep sleep below target. Cooler bedroom (18°C) and earlier bedtime will help.'} "
         f"Sleep debt over 7 days: {sleep_debt_7d:.1f}h."),
        ("HRV & Recovery", "♡",
         f"HRV at {today['hrv_rmssd']:.0f} ms is {hrv_delta_pct:+.0f}% vs your 30-day baseline ({hrv30:.0f} ms). "
         f"{'Green light for hard training today.' if hrv_delta_pct > 5 else 'Consider Zone 2 or rest today.' if hrv_delta_pct < -10 else 'Training load is manageable — moderate intensity fine.'}"),
        ("Activity", "◎",
         f"{int(today['steps']):,} steps · {int(today['active_calories'])} kcal active. "
         f"7-day average is {steps7:,.0f} steps/day. "
         f"{'Consistently hitting your goal.' if steps7 >= 8000 else 'A 20-min evening walk will close the gap on your step goal.'}"),
        ("Stress & Mind", "◌",
         f"Stress score {int(today['stress_score'])}/100 · {int(today['mindful_minutes'])}min mindfulness today. "
         f"{'Well-managed stress — HRV benefiting.' if today['stress_score'] < 45 else 'Elevated stress. Box breathing (4-4-4-4) for 10 min can lower HR within the session.' if today['stress_score'] < 70 else 'High stress. Prioritise short breathwork and early sleep tonight.'}"),
    ]
    col_i1, col_i2 = st.columns(2)
    for i, (tag, icon, body) in enumerate(insights):
        col = col_i1 if i % 2 == 0 else col_i2
        with col:
            st.markdown(f"""
            <div class="insight-card">
                <div class="insight-tag">{icon}&nbsp;&nbsp;{tag}</div>
                <div class="insight-body">{body}</div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# VITALS
# ═══════════════════════════════════════════════════════════════
elif page == "Vitals":
    st.markdown("<div style='font-size:1.4rem;font-weight:700;color:#E0E4EF;margin-bottom:0.3rem'>Vitals</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.75rem;color:{C_MUTED};margin-bottom:1rem'>"
                f"Heart Rate · HRV · SpO₂ · Temperature · Respiration</div>", unsafe_allow_html=True)

    # ── Top score cards ───────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        lbl, clr = status_info(int(today["readiness_score"]))
        score_card("Readiness", int(today["readiness_score"]), 40, 100, lbl, clr)
    with c2:
        score_card("Resting HR", int(today["resting_hr"]), 40, 90,
                   "Excellent" if today["resting_hr"] < 55 else "Good" if today["resting_hr"] < 65 else "High",
                   C_TEAL if today["resting_hr"] < 55 else C_BLUE if today["resting_hr"] < 65 else C_AMBER,
                   " bpm", f"30d avg: {df['resting_hr'].mean():.0f} bpm")
    with c3:
        score_card("HRV (RMSSD)", int(today["hrv_rmssd"]), 20, 100,
                   "Above Baseline" if today["hrv_rmssd"] >= hrv30 else "Below Baseline",
                   C_TEAL if today["hrv_rmssd"] >= hrv30 else C_AMBER,
                   " ms", f"30d avg: {hrv30:.0f} ms")
    with c4:
        score_card("SpO₂", float(today["spo2"]), 92, 100,
                   "Normal" if today["spo2"] >= 95 else "Low — monitor",
                   C_TEAL if today["spo2"] >= 95 else C_RED, " %")
    with c5:
        temp = float(today["temperature_delta"])
        score_card("Temp Delta", temp, -0.5, 0.5,
                   "Elevated" if temp > 0.3 else "Below" if temp < -0.2 else "Normal",
                   C_RED if abs(temp) > 0.4 else C_AMBER if abs(temp) > 0.2 else C_TEAL,
                   " °C", display=f"{temp:+.2f}")

    # ── HRV chart with bands ──────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Heart Rate Variability — 30 Days (with ±10% Baseline Bands)</div>",
                unsafe_allow_html=True)
    hrv_band_chart(df, hrv30, height=230)

    col_l, col_r = st.columns(2)
    with col_l:
        # ── Resting HR trend ─────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Resting Heart Rate — 30 Days</div>", unsafe_allow_html=True)
        fig_rhr = go.Figure()
        fig_rhr.add_trace(go.Scatter(
            x=df["date"], y=df["resting_hr"], name="Resting HR",
            line=dict(color=C_RED, width=2),
            fill="tozeroy", fillcolor="rgba(192,84,74,0.07)",
            hovertemplate="<b>RHR</b>: %{y:.1f} bpm<extra></extra>",
        ))
        fig_rhr.add_hline(y=df["resting_hr"].mean(), line_dash="dot", line_color=C_MUTED,
                          annotation_text=f"30d avg {df['resting_hr'].mean():.0f}bpm",
                          annotation_font_color=C_MUTED, annotation_font_size=10)
        fig_rhr.update_layout(**{**PLOTLY_BASE, "height": 200})
        st.plotly_chart(fig_rhr, use_container_width=True, config={"displayModeBar": False})

        # ── Respiratory rate ──────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Respiratory Rate — 30 Days</div>", unsafe_allow_html=True)
        line_chart(df, [("respiratory_rate", C_PURPLE, "Resp Rate (breaths/min)")], height=180)

    with col_r:
        # ── SpO2 ─────────────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Blood Oxygen SpO₂ — 30 Days</div>", unsafe_allow_html=True)
        fig_spo = go.Figure()
        fig_spo.add_hrect(y0=0, y1=94, fillcolor="rgba(192,84,74,0.08)", line_width=0,
                          annotation_text="Low", annotation_font_color=C_RED, annotation_font_size=9)
        fig_spo.add_hrect(y0=94, y1=96, fillcolor="rgba(200,149,58,0.06)", line_width=0)
        fig_spo.add_trace(go.Scatter(
            x=df["date"], y=df["spo2"], name="SpO₂ (%)",
            line=dict(color=C_TEAL, width=2),
            fill="tozeroy", fillcolor="rgba(91,191,181,0.07)",
            hovertemplate="<b>SpO₂</b>: %{y:.1f}%<extra></extra>",
        ))
        fig_spo.update_layout(**{**PLOTLY_BASE, "height": 200,
                                 "yaxis": dict(range=[91, 101], gridcolor=C_BORDER, zeroline=False)})
        st.plotly_chart(fig_spo, use_container_width=True, config={"displayModeBar": False})

        # ── Temperature delta ─────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Skin Temperature Delta — 30 Days</div>", unsafe_allow_html=True)
        fig_t = go.Figure()
        fig_t.add_hrect(y0=0.3, y1=1.5, fillcolor="rgba(192,84,74,0.07)", line_width=0,
                        annotation_text="Elevated", annotation_font_color=C_RED, annotation_font_size=9)
        colors_t = [C_RED if v > 0.3 else C_AMBER if v > 0.1 else C_TEAL for v in df["temperature_delta"]]
        fig_t.add_trace(go.Bar(
            x=df["date"], y=df["temperature_delta"], name="Temp Δ (°C)",
            marker_color=colors_t,
            hovertemplate="<b>Temp Δ</b>: %{y:+.2f}°C<extra></extra>",
        ))
        fig_t.update_layout(**{**PLOTLY_BASE, "height": 180, "showlegend": False})
        st.plotly_chart(fig_t, use_container_width=True, config={"displayModeBar": False})

    # ── Vitals metrics table ──────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Current Vitals vs 30-Day Average</div>", unsafe_allow_html=True)
    vitals_data = {
        "Metric":       ["HRV (RMSSD)", "Resting HR", "SpO₂", "Resp Rate", "Temp Delta"],
        "Today":        [f"{today['hrv_rmssd']:.1f} ms", f"{today['resting_hr']:.0f} bpm",
                         f"{today['spo2']:.1f}%", f"{today['respiratory_rate']:.1f} br/min",
                         f"{today['temperature_delta']:+.2f} °C"],
        "30d Average":  [f"{hrv30:.1f} ms", f"{df['resting_hr'].mean():.0f} bpm",
                         f"{df['spo2'].mean():.1f}%", f"{df['respiratory_rate'].mean():.1f} br/min",
                         f"{df['temperature_delta'].mean():+.2f} °C"],
        "Status":       [
            "▲ Above" if today["hrv_rmssd"] > hrv30 else "▼ Below",
            "▼ Lower" if today["resting_hr"] < df["resting_hr"].mean() else "▲ Higher",
            "Normal" if today["spo2"] >= 95 else "Low",
            "Normal" if 12 <= today["respiratory_rate"] <= 16 else "Check",
            "Elevated" if today["temperature_delta"] > 0.3 else "Normal",
        ],
    }
    st.dataframe(pd.DataFrame(vitals_data), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════
# SLEEP
# ═══════════════════════════════════════════════════════════════
elif page == "Sleep":
    st.markdown("<div style='font-size:1.4rem;font-weight:700;color:#E0E4EF;margin-bottom:0.3rem'>Sleep</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.75rem;color:{C_MUTED};margin-bottom:1rem'>"
                f"Stages · Trends · Consistency · Guidance</div>", unsafe_allow_html=True)

    t   = df.iloc[-1]
    deep  = float(t["deep_minutes"])
    rem   = float(t["rem_minutes"])
    light = float(t["light_minutes"])
    awake = float(t["awake_minutes"])
    total_sleep_h = (deep + rem + light) / 60
    efficiency_pct = float(t["sleep_efficiency"]) * 100
    latency  = float(t["sleep_latency"])
    bedtime  = float(t["bedtime_hour"])
    bed_h, bed_m = int(bedtime) % 24, int((bedtime % 1) * 60)
    wake_h = (bedtime + total_sleep_h) % 24

    col1, col2 = st.columns([1, 2])
    with col1:
        lbl, clr = status_info(int(t["sleep_score"]))
        score_card("Sleep Score", int(t["sleep_score"]), 40, 100, lbl, clr,
                   sub=f"7d avg: {sleep7:.0f}")
        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
        metric_row("🕙", "Bedtime",      f"{bed_h:02d}:{bed_m:02d}")
        metric_row("☀", "Wake Time",    f"{int(wake_h):02d}:{int((wake_h%1)*60):02d}")
        metric_row("🌙", "Time Asleep",  f"{int(total_sleep_h)}h {int((total_sleep_h%1)*60)}m")
        metric_row("⏱", "Sleep Latency", f"{int(latency)} min",
                   delta=f"{abs(latency-14):.0f}min {'faster' if latency < 14 else 'slower'}",
                   delta_up=latency < 14)
        metric_row("📊", "Efficiency",   f"{efficiency_pct:.0f}%",
                   delta="Good" if efficiency_pct >= 88 else "Below optimal",
                   delta_up=efficiency_pct >= 88)
        metric_row("💙", "Deep Sleep",   f"{int(deep)} min",
                   delta="Target: 80+ min", delta_up=deep >= 80)
        metric_row("💜", "REM Sleep",    f"{int(rem)} min",
                   delta="Target: 90+ min", delta_up=rem >= 90)
        metric_row("⚪", "Light Sleep",  f"{int(light)} min")
        metric_row("⚠", "Awake",        f"{int(awake)} min",
                   delta="Normal" if awake < 30 else "High", delta_up=awake < 30)

    with col2:
        # ── Donut + annotation ────────────────────────────────────────────────
        st.markdown("<div class='section-header'>Last Night — Sleep Stage Breakdown</div>", unsafe_allow_html=True)
        fig_d = go.Figure(go.Pie(
            labels=["Deep", "REM", "Light", "Awake"],
            values=[deep, rem, light, awake],
            hole=0.66,
            marker_colors=["#3A6EA8", "#5BBFB5", "#2C3E5A", "#4A4E5E"],
            textinfo="label+percent",
            textfont=dict(size=11, color="#E0E4EF"),
            hovertemplate="%{label}: %{value:.0f} min (%{percent})<extra></extra>",
        ))
        fig_d.update_layout(
            paper_bgcolor=C_BG, font=dict(color=C_MUTED, family="Inter"),
            margin=dict(l=0, r=0, t=10, b=0), height=230, showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
            annotations=[dict(text=f"<b>{int(t['sleep_score'])}</b>", x=0.5, y=0.55,
                              font=dict(size=32, color="#E0E4EF", family="Inter"), showarrow=False),
                         dict(text="score", x=0.5, y=0.38,
                              font=dict(size=11, color=C_MUTED, family="Inter"), showarrow=False)]
        )
        st.plotly_chart(fig_d, use_container_width=True, config={"displayModeBar": False})

        # ── Stacked sleep stages 14 days ──────────────────────────────────────
        st.markdown("<div class='section-header'>Sleep Stages — Last 14 Nights</div>", unsafe_allow_html=True)
        sleep_stage_bar(df, height=210)

    # ── 30-day sleep score + bedtime consistency ──────────────────────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("<div class='section-header'>Sleep Score — 30 Days</div>", unsafe_allow_html=True)
        line_chart(df, [("sleep_score", C_BLUE, "Sleep Score")], height=190, yrange=[30, 105],
                   show_baseline=(sleep7, f"7d avg {sleep7:.0f}", C_MUTED))
    with col_b:
        st.markdown("<div class='section-header'>Bedtime Consistency — 30 Days</div>", unsafe_allow_html=True)
        fig_bt = go.Figure()
        fig_bt.add_hrect(y0=22.5, y1=23.5, fillcolor="rgba(91,191,181,0.07)", line_width=0,
                         annotation_text="Optimal window", annotation_font_color=C_TEAL, annotation_font_size=9)
        fig_bt.add_trace(go.Scatter(
            x=df["date"], y=df["bedtime_hour"] % 24, name="Bedtime (hour)",
            mode="markers+lines",
            marker=dict(size=5, color=[C_TEAL if 22.0 <= v % 24 <= 24.0 else C_AMBER for v in df["bedtime_hour"]]),
            line=dict(color=C_BLUE, width=1.5),
            hovertemplate="Bedtime: %{y:.2f}h<extra></extra>",
        ))
        fig_bt.update_layout(**{**PLOTLY_BASE, "height": 190,
                                "yaxis": dict(range=[20, 26], gridcolor=C_BORDER, zeroline=False,
                                              tickvals=[20,21,22,23,0,1], ticktext=["8pm","9pm","10pm","11pm","12am","1am"])})
        st.plotly_chart(fig_bt, use_container_width=True, config={"displayModeBar": False})

    # ── Sleep debt trend ──────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Cumulative Sleep Debt — 30 Days (30% daily decay)</div>",
                unsafe_allow_html=True)
    sleep_hours = (df["deep_minutes"] + df["rem_minutes"] + df["light_minutes"]) / 60
    deficit = 7.5 - sleep_hours
    debt_series = []
    acc = 0.0
    for d in deficit:
        acc = max(0, acc + d) * 0.70
        debt_series.append(round(acc, 2))
    fig_debt = go.Figure()
    d_colors = [C_TEAL if v < 1 else C_AMBER if v < 3 else C_RED for v in debt_series]
    fig_debt.add_trace(go.Bar(x=df["date"], y=debt_series, marker_color=d_colors,
                               hovertemplate="Debt: %{y:.2f}h<extra></extra>", showlegend=False))
    fig_debt.add_hline(y=3.0, line_dash="dot", line_color=C_RED,
                       annotation_text="High debt threshold (3h)", annotation_font_color=C_RED,
                       annotation_font_size=10)
    fig_debt.update_layout(**{**PLOTLY_BASE, "height": 190, "showlegend": False})
    st.plotly_chart(fig_debt, use_container_width=True, config={"displayModeBar": False})

    # ── Sleep guidance ────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Science-Backed Sleep Guidance</div>", unsafe_allow_html=True)
    tips = [
        ("Temperature", "🌡",
         "Keep bedroom at 18–20°C (65–68°F). Core body temperature must drop 1–2°C to initiate sleep and maintain deep NREM."),
        ("Consistency", "⏰",
         f"Your avg bedtime: {df['bedtime_hour'].mean()%24:.1f}h. Sleeping within 30 min of your usual time adds ~15 min of deep sleep per night."),
        ("Caffeine Cutoff", "☕",
         "Caffeine's half-life is 5–6h. Cutting off at 2pm keeps it below 25% at midnight — protecting sleep onset latency."),
        ("Light Exposure", "☀",
         "10 min of morning sunlight advances your circadian clock, increasing melatonin onset by ~30 min that night."),
    ]
    cols = st.columns(4)
    for i, (tag, icon, body) in enumerate(tips):
        with cols[i]:
            st.markdown(f"""
            <div class="insight-card">
                <div class="insight-tag">{icon}&nbsp;&nbsp;{tag}</div>
                <div class="insight-body">{body}</div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# ACTIVITY
# ═══════════════════════════════════════════════════════════════
elif page == "Activity":
    st.markdown("<div style='font-size:1.4rem;font-weight:700;color:#E0E4EF;margin-bottom:0.3rem'>Activity</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.75rem;color:{C_MUTED};margin-bottom:1rem'>"
                f"Steps · Calories · Workouts · Training Zones</div>", unsafe_allow_html=True)

    goal = 8500
    avg7_steps = int(df["steps"].tail(7).mean())
    avg7_cal   = int(df["active_calories"].tail(7).mean())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        score_card("Steps Today", int(today["steps"]), 0, goal,
                   "Goal Reached" if today["steps"] >= goal else "In Progress",
                   C_TEAL if today["steps"] >= goal else C_AMBER,
                   sub=f"Goal: {goal:,}")
    with c2:
        score_card("Active Calories", int(today["active_calories"]), 0, 700,
                   "On Track" if today["active_calories"] >= 350 else "Low",
                   C_BLUE if today["active_calories"] >= 350 else C_AMBER,
                   " kcal", sub=f"7d avg: {avg7_cal}")
    with c3:
        score_card("7-Day Avg Steps", avg7_steps, 0, goal,
                   "Above Goal" if avg7_steps >= goal else "Below Goal",
                   C_TEAL if avg7_steps >= goal else C_AMBER,
                   sub=f"Target: {goal:,}")
    with c4:
        wo_count = len(workouts[workouts["date"] >= date.today() - timedelta(days=7)])
        score_card("Workouts (7d)", wo_count, 0, 5,
                   "On Track" if wo_count >= 3 else "Add a session",
                   C_TEAL if wo_count >= 3 else C_AMBER,
                   sub="Target: 3–5/week")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("<div class='section-header'>Daily Steps — Last 14 Days</div>", unsafe_allow_html=True)
        bar_chart(
            df["date"].tail(14).tolist(),
            df["steps"].tail(14).tolist(),
            color_list=[C_TEAL if s >= goal else C_BLUE if s >= 7000 else C_AMBER
                        for s in df["steps"].tail(14)],
            goal_line=(goal, f"Goal {goal:,}"),
            height=240,
        )
    with col_r:
        st.markdown("<div class='section-header'>Active Calories — 30 Days</div>", unsafe_allow_html=True)
        line_chart(df, [("active_calories", C_AMBER, "Active kcal")], height=240,
                   show_baseline=(avg7_cal, f"7d avg {avg7_cal}kcal", C_MUTED))

    # ── Workout log ───────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Recent Workouts</div>", unsafe_allow_html=True)
    zone_color = {"Zone 1": C_MUTED, "Zone 2": C_TEAL, "Zone 3": C_BLUE, "Zone 4": C_AMBER, "Zone 5": C_RED}
    wo_display = workouts.copy()
    wo_display["date"] = wo_display["date"].astype(str)
    wo_display.columns = ["Date", "Type", "Duration (min)", "Calories", "Avg HR (bpm)", "HR Zone"]
    st.dataframe(wo_display, use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        # ── Training zone distribution ────────────────────────────────────────
        st.markdown("<div class='section-header'>Training Zone Distribution (7d)</div>", unsafe_allow_html=True)
        zone_counts = workouts[workouts["date"] >= date.today() - timedelta(days=7)]["hr_zone"].value_counts()
        if not zone_counts.empty:
            fig_z = go.Figure(go.Pie(
                labels=zone_counts.index.tolist(),
                values=zone_counts.values.tolist(),
                hole=0.5,
                marker_colors=[zone_color.get(z, C_MUTED) for z in zone_counts.index],
                textinfo="label+percent",
                textfont=dict(size=10, color="#E0E4EF"),
            ))
            fig_z.update_layout(paper_bgcolor=C_BG, font=dict(color=C_MUTED, family="Inter"),
                                 margin=dict(l=0, r=0, t=10, b=0), height=200, showlegend=False)
            st.plotly_chart(fig_z, use_container_width=True, config={"displayModeBar": False})

    with col_b:
        # ── Activity vs HRV scatter ───────────────────────────────────────────
        st.markdown("<div class='section-header'>Steps vs Next-Day HRV (Lag-1 Correlation)</div>",
                    unsafe_allow_html=True)
        fig_sc = px.scatter(
            df.iloc[:-1], x="steps", y=df["hrv_rmssd"].iloc[1:].values,
            trendline="ols",
            color_discrete_sequence=[C_TEAL],
            labels={"x": "Steps", "y": "Next-Day HRV (ms)"},
        )
        fig_sc.update_traces(marker=dict(size=5, opacity=0.7))
        fig_sc.update_layout(**{**PLOTLY_BASE, "height": 200,
                                "xaxis": dict(title="Steps", gridcolor=C_BORDER),
                                "yaxis": dict(title="Next-Day HRV (ms)", gridcolor=C_BORDER)})
        st.plotly_chart(fig_sc, use_container_width=True, config={"displayModeBar": False})

    # ── Weekly step summary ───────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Weekly Step Summary</div>", unsafe_allow_html=True)
    df_wk = df.copy()
    df_wk["week"] = pd.to_datetime(df_wk["date"]).dt.isocalendar().week
    wk_summary = df_wk.groupby("week").agg(
        avg_steps=("steps", "mean"),
        avg_cal=("active_calories", "mean"),
        avg_hrv=("hrv_rmssd", "mean"),
    ).tail(4).round(0).astype(int)
    wk_summary.columns = ["Avg Steps", "Avg Active Cal", "Avg HRV (ms)"]
    wk_summary.index.name = "Week"
    st.dataframe(wk_summary, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# STRESS
# ═══════════════════════════════════════════════════════════════
elif page == "Stress":
    st.markdown("<div style='font-size:1.4rem;font-weight:700;color:#E0E4EF;margin-bottom:0.3rem'>Stress & Recovery</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.75rem;color:{C_MUTED};margin-bottom:1rem'>"
                f"Stress indicators · Mindfulness · HRV-stress coupling · Recovery techniques</div>",
                unsafe_allow_html=True)

    stress = int(today["stress_score"])
    mindful_today = int(today["mindful_minutes"])
    s_lbl  = "Low" if stress < 35 else "Moderate" if stress < 65 else "High"
    s_clr  = C_TEAL if stress < 35 else C_AMBER if stress < 65 else C_RED

    c1, c2, c3, c4 = st.columns(4)
    with c1: score_card("Stress", stress, 0, 100, s_lbl, s_clr, sub=f"7d avg: {stress7:.0f}")
    with c2: score_card("Readiness", int(today["readiness_score"]), 40, 100, *status_info(int(today["readiness_score"])))
    with c3: score_card("Mindful Today", mindful_today, 0, 30, "Great" if mindful_today >= 10 else "Low", C_TEAL if mindful_today >= 10 else C_AMBER, " min")
    with c4: score_card("Mindful (7d)", mindful_7d, 0, 70, "Above target" if mindful_7d >= 50 else "Below target", C_TEAL if mindful_7d >= 50 else C_AMBER, " min", sub="Target: 10min/day")

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("<div class='section-header'>Stress Score — 30 Days</div>", unsafe_allow_html=True)
        fig_st = go.Figure()
        fig_st.add_hrect(y0=0,  y1=35,  fillcolor="rgba(91,191,181,0.06)",  line_width=0,
                         annotation_text="Low", annotation_font_color=C_TEAL, annotation_font_size=9)
        fig_st.add_hrect(y0=35, y1=65,  fillcolor="rgba(200,149,58,0.05)",  line_width=0,
                         annotation_text="Moderate", annotation_font_color=C_AMBER, annotation_font_size=9)
        fig_st.add_hrect(y0=65, y1=100, fillcolor="rgba(192,84,74,0.05)",   line_width=0,
                         annotation_text="High", annotation_font_color=C_RED, annotation_font_size=9)
        fig_st.add_trace(go.Scatter(
            x=df["date"], y=df["stress_score"], name="Stress",
            line=dict(color=C_AMBER, width=2),
            fill="tozeroy", fillcolor="rgba(200,149,58,0.08)", mode="lines",
            hovertemplate="<b>Stress</b>: %{y:.0f}<extra></extra>",
        ))
        fig_st.update_layout(**{**PLOTLY_BASE, "height": 230,
                                "yaxis": dict(range=[0, 100], gridcolor=C_BORDER, zeroline=False)})
        st.plotly_chart(fig_st, use_container_width=True, config={"displayModeBar": False})

    with col_r:
        st.markdown("<div class='section-header'>Mindful Minutes — 30 Days</div>", unsafe_allow_html=True)
        mindful_colors = [C_TEAL if v >= 10 else C_AMBER if v >= 5 else C_RED for v in df["mindful_minutes"]]
        fig_m = go.Figure(go.Bar(
            x=df["date"], y=df["mindful_minutes"], marker_color=mindful_colors,
            hovertemplate="%{x|%b %d}: <b>%{y:.0f} min</b><extra></extra>",
        ))
        fig_m.add_hline(y=10, line_dash="dot", line_color=C_TEAL,
                        annotation_text="10 min/day target", annotation_font_color=C_TEAL,
                        annotation_font_size=10)
        fig_m.update_layout(**{**PLOTLY_BASE, "height": 230, "showlegend": False})
        st.plotly_chart(fig_m, use_container_width=True, config={"displayModeBar": False})

    # ── HRV vs Stress scatter (inverse relationship) ───────────────────────────
    st.markdown("<div class='section-header'>HRV vs Stress — 30-Day Relationship</div>", unsafe_allow_html=True)
    fig_hs = px.scatter(
        df, x="stress_score", y="hrv_rmssd",
        trendline="ols",
        color_discrete_sequence=[C_BLUE],
        labels={"stress_score": "Stress Score", "hrv_rmssd": "HRV (ms)"},
    )
    fig_hs.update_traces(marker=dict(size=6, opacity=0.7))
    fig_hs.update_layout(**{**PLOTLY_BASE, "height": 220,
                            "xaxis": dict(title="Stress Score", gridcolor=C_BORDER),
                            "yaxis": dict(title="HRV (ms)", gridcolor=C_BORDER)})
    st.plotly_chart(fig_hs, use_container_width=True, config={"displayModeBar": False})

    # ── Recovery techniques ────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Evidence-Based Recovery Techniques</div>", unsafe_allow_html=True)
    techs = [
        ("Box Breathing",   "◎", "4-4-4-4 pattern activates the parasympathetic nervous system within 2–3 minutes. HRV rises 8–12% during the session."),
        ("Cold Exposure",   "❄", "30–60 sec cold shower triggers norepinephrine release (+300%). Sustained HRV benefit for 2h post-exposure."),
        ("Nature Walk",     "◌", "20 minutes outdoors reduces salivary cortisol by 12–15% and improves HRV within the hour."),
        ("Mindful Session", "◯", "10 min daily mindfulness shows measurable HRV improvement within 8 weeks — effect size d=0.5."),
    ]
    cols = st.columns(4)
    for i, (tag, icon, body) in enumerate(techs):
        with cols[i]:
            st.markdown(f"""
            <div class="insight-card">
                <div class="insight-tag">{icon}&nbsp;&nbsp;{tag}</div>
                <div class="insight-body">{body}</div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# AI COACH
# ═══════════════════════════════════════════════════════════════
elif page == "AI Coach":
    st.markdown("<div style='font-size:1.4rem;font-weight:700;color:#E0E4EF'>AI Health Coach</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.75rem;color:{C_MUTED};margin-bottom:1rem'>"
                f"Powered by LangGraph · RAG (ChromaDB) · GPT-4o</div>", unsafe_allow_html=True)

    # ── Agent routing indicator ────────────────────────────────────────────────
    a1, a2, a3, a4, a5 = st.columns(5)
    for col, name, icon, active in zip(
        [a1, a2, a3, a4, a5],
        ["Sleep Agent", "Activity Agent", "Stress Agent", "Explore Agent", "General Agent"],
        ["💤", "◎", "◌", "◯", "⊙"],
        [False, False, False, False, True],
    ):
        border = C_TEAL if active else C_BORDER
        col.markdown(f"""
        <div style="background:#181C27;border:1px solid {border};border-radius:10px;
                    padding:0.6rem;text-align:center;margin:0.2rem 0">
            <div style="font-size:1rem">{icon}</div>
            <div style="font-size:0.62rem;color:{'#5BBFB5' if active else C_MUTED};
                        letter-spacing:0.08em;margin-top:2px">{name}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [{
            "role": "assistant",
            "content": (
                f"Hello {USER_NAMES[user_id].split()[0]} — I'm your MyOura health companion.\n\n"
                f"**Today:** Readiness **{int(today['readiness_score'])}/100** · "
                f"Sleep **{int(today['sleep_score'])}/100** · "
                f"HRV **{today['hrv_rmssd']:.0f} ms** "
                f"({'▲ above' if today['hrv_rmssd'] >= hrv30 else '▼ below'} your {hrv30:.0f}ms baseline) · "
                f"Steps **{int(today['steps']):,}**\n\n"
                "What would you like to explore?"
            )
        }]

    for msg in st.session_state.chat_history:
        css = "chat-user" if msg["role"] == "user" else "chat-ai"
        prefix = "You" if msg["role"] == "user" else "⊙ MyOura"
        st.markdown(f"""
        <div class="{css}">
            <div style="font-size:0.62rem;font-weight:600;letter-spacing:0.1em;
                        color:{C_MUTED};margin-bottom:5px;text-transform:uppercase">{prefix}</div>
            {msg['content']}
        </div>""", unsafe_allow_html=True)

    # Compute once — used in responses AND in the RAG expander below
    hrv_delta_pct = pct_delta(today["hrv_rmssd"], hrv30)

    user_input = st.chat_input("Ask about your sleep, HRV, activity, stress, or Explore sessions…")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        lower = user_input.lower()

        if any(w in lower for w in ["sleep", "tired", "deep", "rem", "bed"]):
            resp = (
                f"**Sleep Analysis — {USER_NAMES[user_id]}**\n\n"
                f"| Metric | Value | Target | Status |\n|---|---|---|---|\n"
                f"| Sleep Score | {int(today['sleep_score'])}/100 | 80+ | {'✅' if today['sleep_score']>=80 else '⚠'} |\n"
                f"| Deep Sleep | {int(today['deep_minutes'])} min | 80+ min | {'✅' if today['deep_minutes']>=80 else '⚠'} |\n"
                f"| REM Sleep | {int(today['rem_minutes'])} min | 90+ min | {'✅' if today['rem_minutes']>=90 else '⚠'} |\n"
                f"| Efficiency | {today['sleep_efficiency']*100:.0f}% | 88%+ | {'✅' if today['sleep_efficiency']>=0.88 else '⚠'} |\n"
                f"| Sleep Latency | {int(today['sleep_latency'])} min | <20 min | {'✅' if today['sleep_latency']<20 else '⚠'} |\n"
                f"| Sleep Debt (7d) | {sleep_debt_7d:.1f}h | <1h | {'✅' if sleep_debt_7d<1 else '⚠'} |\n\n"
                f"{'Deep and REM look healthy — sleep quality is solid.' if today['sleep_score'] >= 78 else 'To improve: aim for 10pm–10:30pm bedtime, keep bedroom at 18°C, and avoid screens 1h before bed.'}"
            )
        elif any(w in lower for w in ["hrv", "heart", "recovery", "recovery"]):
            resp = (
                f"**HRV & Recovery — {USER_NAMES[user_id]}**\n\n"
                f"- Today's HRV: **{today['hrv_rmssd']:.0f} ms**\n"
                f"- 30-day baseline: **{hrv30:.0f} ms**\n"
                f"- Delta: **{hrv_delta_pct:+.0f}%** vs baseline\n"
                f"- Resting HR: **{today['resting_hr']:.0f} bpm** (30d avg: {df['resting_hr'].mean():.0f})\n\n"
                f"{'✅ Green light — HRV above baseline. Good day for vigorous training.' if hrv_delta_pct > 5 else '⚠ HRV below baseline. Choose Zone 2 cardio or rest. Pushing hard risks deeper suppression.' if hrv_delta_pct < -10 else '🟡 HRV near baseline. Moderate intensity training is appropriate today.'}"
            )
        elif any(w in lower for w in ["step", "activ", "workout", "exercise", "calories"]):
            recent_wo = workouts.head(3)
            wo_str = "\n".join([f"- {r['type']} · {r['duration_min']}min · {r['calories']} kcal · {r['hr_zone']}"
                                for _, r in recent_wo.iterrows()])
            resp = (
                f"**Activity — {USER_NAMES[user_id]}**\n\n"
                f"- Steps today: **{int(today['steps']):,}** (goal: {8500:,})\n"
                f"- Active calories: **{int(today['active_calories'])} kcal**\n"
                f"- 7-day avg steps: **{steps7:,.0f}**\n\n"
                f"**Recent workouts:**\n{wo_str}\n\n"
                f"{'✅ Consistently meeting your activity goal.' if steps7 >= 8000 else '⚠ Below weekly step target. A 20-min walk after dinner adds ~2,000 steps and lowers post-meal glucose.'}"
            )
        elif any(w in lower for w in ["stress", "anxious", "burnout", "relax", "mindful"]):
            resp = (
                f"**Stress & Recovery — {USER_NAMES[user_id]}**\n\n"
                f"- Stress score: **{int(today['stress_score'])}/100** ({'Low' if today['stress_score']<35 else 'Moderate' if today['stress_score']<65 else 'High'})\n"
                f"- Mindful minutes today: **{int(today['mindful_minutes'])} min**\n"
                f"- Mindful minutes (7d): **{mindful_7d} min** (target: 70 min)\n"
                f"- HRV trend: **{hrv_delta_pct:+.0f}%** vs 30d baseline\n\n"
                f"{'✅ Stress is well-managed — HRV is benefiting.' if today['stress_score']<45 else '**Box breathing (4-4-4-4, 10 min)** can raise HRV by 8-12% within the session. Try it before bed tonight.' if today['stress_score']<70 else '⚠ High stress. Prioritise: 10min box breathing, screen-free evening, 8h sleep target.'}"
            )
        elif any(w in lower for w in ["explore", "meditat", "breath", "session", "guided"]):
            resp = (
                f"**Explore Recommendations — {USER_NAMES[user_id]}**\n\n"
                f"Based on your state (HRV {hrv_delta_pct:+.0f}%, sleep debt {sleep_debt_7d:.1f}h, stress {int(today['stress_score'])}):\n\n"
                f"1. **{'Box Breathing' if today['stress_score'] > 50 else 'Restful Breathing'}** "
                f"(Breathe · 7 min) — {'stress is elevated; resonance-frequency breathing raises HRV 10% within session' if today['stress_score']>50 else 'low breathing rate activates parasympathetic system'}\n"
                f"2. **{'Quiet Your Mind Into Sleep' if sleep_debt_7d > 2 else 'Evening Reflection'}** "
                f"(Sleep · {'8' if sleep_debt_7d>2 else '7'} min) — {'sleep debt at ' + str(round(sleep_debt_7d,1)) + 'h; faster onset session recommended' if sleep_debt_7d>2 else 'evening practice to process and release the day'}\n"
                f"3. **{'Beat Burnout' if today['stress_score'] > 65 else 'Mindful Meditation'}** "
                f"(Meditate · {'3' if today['stress_score']>65 else '10'} min) — personalised to your current goal: **{prof['goal']}**\n\n"
                f"Head to the **Explore** page for the full catalog and biometric impact estimates."
            )
        else:
            r_lbl, _ = status_info(int(today["readiness_score"]))
            s_lbl2, _ = status_info(int(today["sleep_score"]))
            resp = (
                f"**Health Summary — {USER_NAMES[user_id]}**\n\n"
                f"| Metric | Today | Status |\n|---|---|---|\n"
                f"| Readiness | {int(today['readiness_score'])}/100 | {r_lbl} |\n"
                f"| Sleep | {int(today['sleep_score'])}/100 | {s_lbl2} |\n"
                f"| HRV | {today['hrv_rmssd']:.0f} ms | {hrv_delta_pct:+.0f}% vs baseline |\n"
                f"| Resting HR | {today['resting_hr']:.0f} bpm | {'Good' if today['resting_hr']<65 else 'High'} |\n"
                f"| Steps | {int(today['steps']):,} | {'On track' if today['steps']>=7500 else 'Keep moving'} |\n"
                f"| Sleep Debt | {sleep_debt_7d:.1f}h | {'Low' if sleep_debt_7d<1 else 'Moderate' if sleep_debt_7d<3 else 'High'} |\n"
                f"| Stress | {int(today['stress_score'])}/100 | {'Low' if today['stress_score']<35 else 'Moderate' if today['stress_score']<65 else 'High'} |\n\n"
                f"Goal: **{prof['goal']}** · Age: {prof['age']} · Chronotype: {prof['chronotype'].capitalize()}\n\n"
                "Ask me about sleep, HRV, activity, stress, or Explore sessions."
            )

        st.session_state.chat_history.append({"role": "assistant", "content": resp})
        st.rerun()

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    prompts = ["How was my sleep?", "Should I train today?", "What's my HRV trend?",
               "How to reduce stress?", "Suggest an Explore session"]
    cols = st.columns(5)
    for col, prompt in zip(cols, prompts):
        if col.button(prompt, key=f"q_{prompt}"):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            st.rerun()

    # ── RAG grounding display ──────────────────────────────────────────────────
    with st.expander("⊙ How the AI is grounded (RAG context snippet)"):
        st.markdown(f"""
        ```
        [USER DATA — GROUND TRUTH — DO NOT CONTRADICT]
        Sleep score (7d avg):   {sleep7:.0f}/100
        Sleep debt (7d):        {sleep_debt_7d:.1f} hours
        HRV baseline (30d):     {hrv30:.0f} ms
        HRV today:              {today['hrv_rmssd']:.0f} ms  ({hrv_delta_pct:+.0f}% vs baseline)
        Readiness (EMA):        {today['readiness_score']:.0f}/100
        Resting HR:             {today['resting_hr']:.0f} bpm
        Daily steps (7d avg):   {steps7:,.0f}
        Mindful minutes (7d):   {mindful_7d} min
        Primary goal:           {prof['goal']}

        [SYSTEM] LLM must explain what the ranking model recommends.
        It cannot override or re-rank the model's output.
        ```
        """)


# ═══════════════════════════════════════════════════════════════
# EXPLORE
# ═══════════════════════════════════════════════════════════════
elif page == "Explore":
    try:
        from streamlit_app.pages.explore_page import render as render_explore
        render_explore()
    except ImportError:
        from pages.explore_page import render as render_explore
        render_explore()


# ═══════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════
elif page == "Evaluation":
    st.markdown("<div style='font-size:1.4rem;font-weight:700;color:#E0E4EF;margin-bottom:0.3rem'>Evaluation</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:0.75rem;color:{C_MUTED};margin-bottom:1rem'>"
                f"LLM-as-Judge · Shadow Testing · Causal Uplift · System Latency</div>", unsafe_allow_html=True)

    # ── Top metrics ───────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: score_card("Faithfulness",    int(2.6/3*100), 0, 100, "2.6 / 3.0",  C_TEAL)
    with c2: score_card("Personalization", int(2.4/3*100), 0, 100, "2.4 / 3.0",  C_BLUE)
    with c3: score_card("Tone Safety",     int(2.9/3*100), 0, 100, "2.9 / 3.0",  C_TEAL)
    with c4: score_card("Shadow Pass Rate", 87,             0, 100, "87%",         C_TEAL)
    with c5: score_card("Avg Latency",      0,              0, 100, "1.2 s p50",   C_AMBER)

    col_l, col_r = st.columns(2)
    with col_l:
        # ── Radar ────────────────────────────────────────────────────────────
        st.markdown("<div class='section-header'>LLM-as-Judge Rubric (0–3 scale) — This Week</div>",
                    unsafe_allow_html=True)
        categories = ["Factual Faithfulness", "Directional\nCorrectness", "Personalization", "Tone Safety"]
        prod_scores = [2.6, 2.5, 2.4, 2.9]
        chal_scores = [2.4, 2.7, 2.6, 2.8]
        fig_r = go.Figure()
        for name, scores, color in [("Production v1", prod_scores, C_TEAL), ("Challenger v2", chal_scores, C_BLUE)]:
            r2, g2, b2 = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
            fig_r.add_trace(go.Scatterpolar(
                r=scores + [scores[0]], theta=categories + [categories[0]],
                fill="toself", name=name, line_color=color,
                fillcolor=f"rgba({r2},{g2},{b2},0.12)",
            ))
        fig_r.update_layout(
            polar=dict(bgcolor="#181C27",
                       radialaxis=dict(visible=True, range=[0, 3], color=C_MUTED, gridcolor=C_BORDER),
                       angularaxis=dict(color=C_MUTED, tickfont=dict(size=10))),
            paper_bgcolor=C_BG, font=dict(color=C_MUTED, family="Inter"),
            height=300, margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_r, use_container_width=True, config={"displayModeBar": False})

        # ── Judge scores per criterion ────────────────────────────────────────
        st.markdown("<div class='section-header'>Rubric Score Breakdown</div>", unsafe_allow_html=True)
        rubric_df = pd.DataFrame({
            "Criterion": ["Factual Faithfulness", "Directional Correctness", "Personalization", "Tone Safety"],
            "Description": [
                "Response only cites numbers from the user's data",
                "Recommendation direction matches model output",
                "Insight is specific to this user's state",
                "No clinical claims, appropriate hedging",
            ],
            "Production": ["2.6 / 3", "2.5 / 3", "2.4 / 3", "2.9 / 3"],
            "Challenger": ["2.4 / 3", "2.7 / 3", "2.6 / 3", "2.8 / 3"],
            "Δ": ["-0.2", "+0.2", "+0.2", "-0.1"],
        })
        st.dataframe(rubric_df, use_container_width=True, hide_index=True)

    with col_r:
        # ── Latency distribution ──────────────────────────────────────────────
        st.markdown("<div class='section-header'>Response Latency Distribution (ms)</div>",
                    unsafe_allow_html=True)
        np.random.seed(42)
        latencies = np.concatenate([
            np.random.normal(1200, 200, 300),
            np.random.normal(2800, 400, 40),
        ])
        fig_lat = go.Figure(go.Histogram(
            x=latencies, nbinsx=40,
            marker_color=C_BLUE, opacity=0.8,
            hovertemplate="Latency %{x:.0f}ms: %{y} requests<extra></extra>",
        ))
        for p, label, color in [(1200, "p50", C_TEAL), (1800, "p95", C_AMBER), (3200, "p99", C_RED)]:
            fig_lat.add_vline(x=p, line_dash="dot", line_color=color,
                              annotation_text=label, annotation_font_color=color,
                              annotation_font_size=10)
        fig_lat.update_layout(**{**PLOTLY_BASE, "height": 200, "showlegend": False,
                                 "xaxis": dict(title="Latency (ms)", gridcolor=C_BORDER),
                                 "yaxis": dict(title="Requests", gridcolor=C_BORDER)})
        st.plotly_chart(fig_lat, use_container_width=True, config={"displayModeBar": False})

        # ── Shadow test results ───────────────────────────────────────────────
        st.markdown("<div class='section-header'>Shadow Test Results — Ranking Divergence</div>",
                    unsafe_allow_html=True)
        shadow = pd.DataFrame([
            {"Member": "Sarah K.",  "Production": "consistent_bedtime", "Challenger": "morning_light",   "Diverged": "Yes", "Winner": "Production", "HRV Δ": "+4%"},
            {"Member": "James M.",  "Production": "zone2_cardio",       "Challenger": "zone2_cardio",    "Diverged": "No",  "Winner": "—",          "HRV Δ": "—"},
            {"Member": "Priya S.",  "Production": "box_breathing",      "Challenger": "cold_shower",     "Diverged": "Yes", "Winner": "Challenger", "HRV Δ": "+7%"},
            {"Member": "David R.",  "Production": "earlier_bedtime",    "Challenger": "earlier_bedtime", "Diverged": "No",  "Winner": "—",          "HRV Δ": "—"},
            {"Member": "Emma L.",   "Production": "strength_training",  "Challenger": "yoga",            "Diverged": "Yes", "Winner": "Production", "HRV Δ": "+2%"},
        ])
        st.dataframe(shadow, use_container_width=True, hide_index=True)

    # ── Uplift by segment ──────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Intervention Uplift by User Segment (PSM-adjusted)</div>",
                unsafe_allow_html=True)
    uplift_data = pd.DataFrame([
        {"Segment": "High sleep debt (>3h)", "N Treated": 142, "N Control": 138, "Sleep Score Δ": +4.2, "HRV Δ %": +6.1, "p-value": 0.003, "Significant": "✅"},
        {"Segment": "HRV declining (>−10%)", "N Treated": 89,  "N Control": 91,  "Sleep Score Δ": +2.8, "HRV Δ %": +8.4, "p-value": 0.012, "Significant": "✅"},
        {"Segment": "Low readiness (<60)",   "N Treated": 63,  "N Control": 59,  "Sleep Score Δ": +3.1, "HRV Δ %": +4.9, "p-value": 0.041, "Significant": "✅"},
        {"Segment": "High stress (>65)",     "N Treated": 77,  "N Control": 74,  "Sleep Score Δ": +1.9, "HRV Δ %": +3.2, "p-value": 0.087, "Significant": "—"},
        {"Segment": "Evening chronotype",    "N Treated": 104, "N Control": 99,  "Sleep Score Δ": +5.1, "HRV Δ %": +7.3, "p-value": 0.001, "Significant": "✅"},
    ])
    st.dataframe(uplift_data, use_container_width=True, hide_index=True)

    # ── Weekly eval trend ─────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>LLM-as-Judge Score Trend — Last 8 Weeks</div>",
                unsafe_allow_html=True)
    weeks = [f"W{i}" for i in range(1, 9)]
    faithfulness   = [2.1, 2.2, 2.3, 2.4, 2.5, 2.5, 2.6, 2.6]
    personalization = [1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.4]
    fig_wk = go.Figure()
    for name, vals, color in [("Faithfulness", faithfulness, C_TEAL), ("Personalization", personalization, C_BLUE)]:
        fig_wk.add_trace(go.Scatter(
            x=weeks, y=vals, name=name,
            line=dict(color=color, width=2),
            mode="lines+markers", marker=dict(size=5),
            hovertemplate=f"<b>{name}</b>: %{{y}}<extra></extra>",
        ))
    fig_wk.add_hline(y=3.0, line_dash="dot", line_color=C_MUTED,
                     annotation_text="Max (3.0)", annotation_font_color=C_MUTED, annotation_font_size=10)
    fig_wk.update_layout(**{**PLOTLY_BASE, "height": 220,
                            "yaxis": dict(range=[1.5, 3.2], gridcolor=C_BORDER, zeroline=False),
                            "legend": dict(bgcolor="rgba(0,0,0,0)")})
    st.plotly_chart(fig_wk, use_container_width=True, config={"displayModeBar": False})
