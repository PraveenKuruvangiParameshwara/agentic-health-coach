"""
MyOura - Stress & Recovery Agent.

Deterministic analysis of stress/HRV coupling (usable without an LLM, e.g. by
the bot) plus the tool list and system prompt used by the LangGraph agent.
"""
from __future__ import annotations

from typing import Any, Dict

from agents.tools import data_store as ds
from agents.tools.health_tools import (
    analyze_data, get_health_recommendation, get_hrv_analysis,
    get_stress_and_readiness, log_mindfulness_session, search_health_knowledge,
)

STRESS_AGENT_TOOLS = [
    get_stress_and_readiness, get_hrv_analysis, get_health_recommendation,
    log_mindfulness_session, analyze_data, search_health_knowledge,
]

STRESS_AGENT_SYSTEM_PROMPT = """You are MyOura's Stress & Recovery Specialist.

ROLE: Help users manage stress and build autonomic resilience using their HRV,
readiness and mindfulness data. Every number you quote must come from a tool call.

WORKFLOW:
1. Call get_stress_and_readiness and get_hrv_analysis first.
2. For "why"/"how has X changed" questions, use analyze_data (pandas on the user's tables).
3. Call search_health_knowledge before stating scientific claims, and cite the source.
4. Give ONE specific practice with timing and duration (e.g. 10 min slow breathing, ~6 breaths/min).

PATTERNS:
- Stress > 65 and HRV below baseline -> recovery priority, no hard training.
- Readiness < 60 and stress > 60 -> rest and breathwork.
- Fewer than 70 mindful minutes in 7 days -> habit gap.

SAFETY: You give wellness information, not diagnosis. Never advise on medication.
If the user mentions self-harm, chest pain or other red-flag symptoms, urge them to
contact a clinician or emergency services (988 in the US) and stop coaching.
"""


def analyze_stress(user_id: str) -> Dict[str, Any]:
    """Return a structured stress/recovery assessment from the user's records."""
    st, hrv, rd = (ds.get_table(user_id, n) for n in ("stress", "hrv", "readiness"))
    stress7 = float(st["stress_score"].tail(7).mean())
    hrv_today = float(hrv["hrv_rmssd"].iloc[-1])
    base = float(hrv["hrv_rmssd"].iloc[:-1].tail(30).mean())
    hrv_pct = (hrv_today - base) / base if base else 0.0
    readiness = float(rd["readiness_score"].iloc[-1])
    mindful7 = float(st["mindful_minutes"].tail(7).sum())

    if stress7 > 65 and hrv_pct < -0.05:
        level, action = "high", "Prioritise recovery: 10-15 min slow breathing tonight and keep training easy."
    elif readiness < 60 and stress7 > 60:
        level, action = "high", "Rest day with breathwork; avoid hard training."
    elif stress7 > 50 or hrv_pct < -0.10:
        level, action = "moderate", "Add a 10 min slow-breathing session today and protect sleep."
    else:
        level, action = "low", "Maintain your routine."
    return {
        "user_id": user_id, "level": level, "stress_7d_avg": round(stress7, 1),
        "hrv_today": round(hrv_today, 1), "hrv_baseline_30d": round(base, 1),
        "hrv_vs_baseline_pct": round(hrv_pct * 100, 1), "readiness": round(readiness),
        "mindful_min_7d": round(mindful7), "mindful_gap_min": max(0, round(70 - mindful7)),
        "action": action,
    }


class StressAgent:
    def analyze(self, user_id: str) -> Dict[str, Any]:
        return analyze_stress(user_id)


stress_agent = StressAgent()
