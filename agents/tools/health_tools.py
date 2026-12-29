"""
MyOura - Data-backed LangGraph tools.

Replaces the previous hardcoded tool outputs. Every number returned here is
computed from the user's own records, so agents can only ground answers in
real data. Each tool returns a compact text block the LLM can quote.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_core.tools import tool

from agents.tools import data_store as ds
from agents.tools.sandbox import run_sandboxed_analysis

STATE_DIR = Path(__file__).resolve().parents[2] / "data" / "user_state"


def _err(user_id: str) -> str:
    return f"No data found for user '{user_id}'. Known users: {', '.join(ds.list_users())}."


def _trend(series, tol: float = 0.05) -> str:
    """Compare the last 7 days with the 30 days before them."""
    if len(series) < 14:
        return "insufficient data"
    recent, base = series.tail(7).mean(), series.iloc[:-7].tail(30).mean()
    if base == 0:
        return "stable"
    delta = (recent - base) / abs(base)
    word = "RISING" if delta > tol else "DECLINING" if delta < -tol else "STABLE"
    return f"{word} ({delta:+.1%} vs prior baseline)"


def _hm(minutes: float) -> str:
    return f"{int(minutes // 60)}h {int(minutes % 60):02d}m"


# ── Analysis tools ────────────────────────────────────────────────────────────

@tool
def get_sleep_analysis(user_id: str, days: int = 7) -> str:
    """Sleep analysis from the user's records: score, stages, efficiency, latency, debt, trend. `days` = window for averages."""
    try:
        df = ds.get_table(user_id, "sleep")
    except ds.UnknownUserError:
        return _err(user_id)
    last, win = df.iloc[-1], df.tail(days)
    asleep = last["time_asleep_minutes"]
    debt = max(0.0, (450 - win["time_asleep_minutes"]).sum() / 60)  # vs 7.5h target
    return (
        f"Sleep Analysis — {user_id} (latest night {last['date']:%Y-%m-%d})\n"
        f"Sleep score:        {last['sleep_score']:.0f}/100  ({days}d avg {win['sleep_score'].mean():.0f}, trend {_trend(df['sleep_score'])})\n"
        f"Time asleep:        {_hm(asleep)} (target 7h 30m)\n"
        f"Sleep debt ({days}d):    {debt:.1f} h vs 7.5h/night\n"
        f"Deep / REM / Light: {last['deep_minutes']:.0f} / {last['rem_minutes']:.0f} / {last['light_minutes']:.0f} min\n"
        f"Efficiency:         {last['sleep_efficiency']:.0f}%  (flag if <85%)\n"
        f"Latency:            {last['latency_minutes']:.0f} min  (flag if >30)\n"
        f"Respiratory rate:   {last['respiratory_rate']:.1f} /min\n"
        f"Lowest HR:          {last['lowest_heart_rate']:.0f} bpm\n"
        f"Temp deviation:     {last['temperature_delta']:+.2f} °C"
    )


@tool
def get_hrv_analysis(user_id: str) -> str:
    """HRV (RMSSD) today vs 7d/30d baselines, trend, resting HR, and an HRV-guided training signal."""
    try:
        hrv, rd = ds.get_table(user_id, "hrv"), ds.get_table(user_id, "readiness")
    except ds.UnknownUserError:
        return _err(user_id)
    today = hrv.iloc[-1]["hrv_rmssd"]
    base30 = hrv["hrv_rmssd"].iloc[:-1].tail(30).mean()
    pct = (today - base30) / base30 if base30 else 0.0
    signal = "GREEN — normal training" if pct > -0.05 else "AMBER — moderate only" if pct > -0.15 else "RED — recovery focus"
    rhr = rd["resting_heart_rate"]
    return (
        f"HRV Analysis — {user_id} ({hrv.iloc[-1]['date']:%Y-%m-%d})\n"
        f"Today's HRV (RMSSD): {today:.1f} ms\n"
        f"30-day baseline:     {base30:.1f} ms  ({pct:+.1%} today)\n"
        f"7-day mean:          {hrv['hrv_rmssd'].tail(7).mean():.1f} ms, trend {_trend(hrv['hrv_rmssd'])}\n"
        f"Resting HR:          {rhr.iloc[-1]:.0f} bpm (7d avg {rhr.tail(7).mean():.0f}, 30d avg {rhr.tail(30).mean():.0f})\n"
        f"Training signal:     {signal}"
    )


@tool
def get_activity_summary(user_id: str) -> str:
    """Steps, active calories, activity score, sedentary time and weekly trend."""
    try:
        df = ds.get_table(user_id, "activity")
    except ds.UnknownUserError:
        return _err(user_id)
    last, wk = df.iloc[-1], df.tail(7)
    active_min = (wk["medium_activity_hours"] + wk["high_activity_hours"]).sum() * 60
    return (
        f"Activity Summary — {user_id} ({last['date']:%Y-%m-%d})\n"
        f"Steps today:         {last['steps']:,.0f}  (7d avg {wk['steps'].mean():,.0f}, trend {_trend(df['steps'])})\n"
        f"Active calories:     {last['active_calories']:.0f} kcal\n"
        f"Activity score:      {last['activity_score']:.0f}/100 (7d avg {wk['activity_score'].mean():.0f})\n"
        f"Moderate+vigorous:   {active_min:.0f} min in last 7d (WHO: 150-300/week)\n"
        f"Sedentary today:     {last['sedentary_hours']:.1f} h"
    )


@tool
def get_stress_and_readiness(user_id: str) -> str:
    """Readiness, stress, recovery and mindful minutes from the user's records."""
    try:
        st, rd = ds.get_table(user_id, "stress"), ds.get_table(user_id, "readiness")
    except ds.UnknownUserError:
        return _err(user_id)
    s, r = st.iloc[-1], rd.iloc[-1]
    return (
        f"Readiness & Stress — {user_id} ({r['date']:%Y-%m-%d})\n"
        f"Readiness:           {r['readiness_score']:.0f}/100 (7d avg {rd['readiness_score'].tail(7).mean():.0f}, trend {_trend(rd['readiness_score'])})\n"
        f"HRV balance:         {r['hrv_balance']:.1f}   Recovery index: {r['recovery_index']:.0f}\n"
        f"Temp deviation:      {r['temperature_deviation']:+.2f} °C\n"
        f"Stress score:        {s['stress_score']:.0f}/100 (7d avg {st['stress_score'].tail(7).mean():.0f}, trend {_trend(st['stress_score'])})\n"
        f"Recovery/Resilience: {s['recovery_score']:.0f} / {s['resilience_score']:.0f}\n"
        f"Mindful min (7d):    {st['mindful_minutes'].tail(7).sum():.0f}"
    )


@tool
def get_health_recommendation(
    user_id: str,
    category: Literal["sleep", "activity", "stress", "nutrition", "longevity"],
) -> str:
    """Rule-based, data-driven recommendation for a category. Cites the user's own numbers."""
    try:
        f = ds.user_frames(user_id)
    except ds.UnknownUserError:
        return _err(user_id)
    sl, hrv, ac, st = f["sleep"], f["hrv"], f["activity"], f["stress"]
    if category == "sleep":
        asleep = sl["time_asleep_minutes"].tail(7).mean() / 60
        lat = sl["latency_minutes"].tail(7).mean()
        if asleep < 7:
            return f"Your 7-night average is {asleep:.1f} h, under the 7 h minimum. Move bedtime 30 min earlier for the next 3 nights."
        if lat > 30:
            return f"Average sleep latency is {lat:.0f} min (>30). Try a fixed wind-down and no screens for the last 60 min."
        return f"Sleep duration ({asleep:.1f} h) and latency ({lat:.0f} min) look healthy; keep a consistent schedule."
    if category == "activity":
        pct = (hrv["hrv_rmssd"].iloc[-1] - hrv["hrv_rmssd"].iloc[:-1].tail(30).mean()) / hrv["hrv_rmssd"].iloc[:-1].tail(30).mean()
        if pct < -0.15:
            return f"HRV is {pct:+.0%} vs baseline: keep today to easy Zone 2 or rest."
        steps = ac["steps"].tail(7).mean()
        return f"HRV is near baseline ({pct:+.0%}); training is fine. 7d step average is {steps:,.0f}."
    if category == "stress":
        s, m = st["stress_score"].tail(7).mean(), st["mindful_minutes"].tail(7).sum()
        return f"7d stress average {s:.0f}/100 and {m:.0f} mindful minutes this week. " + (
            "Add a 10-min slow-breathing session daily (about 6 breaths/min)." if s >= 55 or m < 70 else "Maintain your current routine.")
    if category == "nutrition":
        return "Nutrition advice needs intake data we don't collect. General guidance only: adequate protein, regular meals, limit alcohol close to bedtime. Ask a registered dietitian for a plan."
    return "Longevity: consistent sleep, regular aerobic activity (Zone 2) and strength work are the best-supported levers. VO2max is not measured in this dataset."


# ── Actions (persisted per user) ──────────────────────────────────────────────

def _append_state(user_id: str, record: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    with open(STATE_DIR / f"{user_id}.jsonl", "a") as fh:
        fh.write(json.dumps(record) + "\n")


@tool
def update_user_goal(user_id: str, new_goal: str) -> str:
    """Record the user's new primary health goal (persisted)."""
    try:
        ds.get_profile(user_id)
    except ds.UnknownUserError:
        return _err(user_id)
    _append_state(user_id, {"type": "goal", "goal": new_goal})
    return f"Saved primary goal '{new_goal}' for {user_id}."


@tool
def log_mindfulness_session(user_id: str, minutes: float) -> str:
    """Log a mindfulness session (persisted) and report the weekly total vs the 70 min/week target."""
    try:
        base = ds.get_table(user_id, "stress")["mindful_minutes"].tail(7).sum()
    except ds.UnknownUserError:
        return _err(user_id)
    if not 0 < minutes <= 240:
        return "Minutes must be between 0 and 240."
    _append_state(user_id, {"type": "mindfulness", "minutes": minutes})
    logged = 0.0
    p = STATE_DIR / f"{user_id}.jsonl"
    for line in p.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("type") == "mindfulness":
            logged += rec["minutes"]
    total = base + logged
    return f"Logged {minutes:.0f} min. Weekly total {total:.0f}/70 min ({'goal met' if total >= 70 else f'{70 - total:.0f} min to go'})."


@tool
def analyze_data(user_id: str, question: str, code: str) -> str:
    """Answer a quantitative question by running pandas code on the user's data.
    Available DataFrames: sleep, hrv, activity, stress, readiness (columns per table; each has `date`).
    Use pd/np. Assign the final answer to a variable named `result`. `question` is logged for audit."""
    return run_sandboxed_analysis(user_id, code)


@tool
def search_health_knowledge(query: str, category: str = "") -> str:
    """Search the cited health-science knowledge base. Returns passages with source citations; cite them in answers."""
    from rag.knowledge.kb import search
    hits = search(query, category=category or None, k=3)
    if not hits:
        return "No relevant knowledge found."
    return "\n\n".join(f"[{h['id']}] {h['text']}\nSource: {h['source']}" for h in hits)


DATA_TOOLS = [
    get_sleep_analysis, get_hrv_analysis, get_activity_summary,
    get_stress_and_readiness, get_health_recommendation,
    update_user_goal, log_mindfulness_session,
    analyze_data, search_health_knowledge,
]
