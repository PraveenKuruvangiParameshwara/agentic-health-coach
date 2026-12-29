"""
MyOura - Explore Agent
Specialized LangGraph agent for Explore tab session recommendation and explanation.

Design principle: The ranking engine's session choice is the authoritative intent.
The LLM serving layer must explain *why that session* fits the user — not re-rank
or override the model's output. This mirrors Ditto's pattern of ensuring the GenAI
layer serves the model's intent rather than overriding it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from loguru import logger

from config.settings import settings
from models.explore.explore_catalog import (
    CATALOG_BY_ID,
    CATALOG_BY_CATEGORY,
    ExploreCategory,
    SessionIntent,
    recommend_sessions,
    estimate_post_session_impact,
    record_session_outcome,
)
from rag.retrieval.health_rag import rag_engine


# ─────────────────────────────────────────────
# EXPLORE TOOLS (used inside LangGraph ToolNode)
# ─────────────────────────────────────────────

@tool
def get_explore_recommendations(
    user_id: str,
    category: Literal["meditate", "breathe", "sleep", "learn", "all"] = "all",
    max_duration_minutes: int = 30,
    time_of_day: Literal["morning", "afternoon", "evening", "night"] = "evening",
) -> str:
    """
    Recommend Explore tab sessions (Meditate, Breathe, Sleep, Learn) based on
    the user's current physiological state. Returns top sessions with reasoning.
    """
    # Mock user physio state — production: from Databricks + UserRepresentationModel
    user_physio = {
        "hrv_pct_change_7d": -0.12,
        "sleep_debt_7d": 2.1,
        "readiness_ema": 74.0,
        "sleep_score_ema": 76.0,
        "avg_stress_7d": 58.0,
        "avg_mindful_minutes_7d": 5.0,
        "time_of_day": time_of_day,
    }

    cat_enum = None if category == "all" else ExploreCategory(category)
    results = recommend_sessions(
        user_physio=user_physio,
        category=cat_enum,
        top_k=5,
        max_duration_minutes=max_duration_minutes,
    )

    if not results:
        return f"No sessions found for category={category} with duration ≤ {max_duration_minutes} min."

    lines = [f"Top Explore sessions for {user_id} ({category}, ≤{max_duration_minutes}min, {time_of_day}):"]
    for i, rec in enumerate(results, 1):
        s = rec.session
        lines.append(
            f"\n{i}. [{s.category.value.upper()}] {s.title} ({s.duration_minutes}min, "
            f"{s.provider.value}) — score: {rec.score:.2f}"
        )
        for r in rec.reasons:
            lines.append(f"   • {r}")

    return "\n".join(lines)


@tool
def get_session_details(session_id: str) -> str:
    """
    Retrieve full details for a specific Explore session including description,
    intents, physiological targets, and expected post-session biometric impact.
    """
    session = CATALOG_BY_ID.get(session_id)
    if not session:
        ids = list(CATALOG_BY_ID.keys())[:10]
        return f"Session '{session_id}' not found. Valid IDs include: {ids}"

    impact = estimate_post_session_impact(session)
    return f"""
Session: {session.title}
Category: {session.category.value} | Type: {session.session_type.value}
Duration: {session.duration_minutes} min | Provider: {session.provider.value}
Intents: {', '.join(i.value for i in session.intents)}
Description: {session.description}
Physiological targets: {', '.join(session.targets)}

Expected post-session impact:
  • HRV: {impact.expected_hrv_delta_pct*100:+.0f}% change
  • Resting HR: {impact.expected_rhr_delta_bpm:+.0f} bpm
  • Stress score: {impact.expected_stress_delta:+.0f} points
  • Sleep onset latency: {impact.expected_sleep_latency_delta_min:+.0f} min
  • Evidence: {impact.evidence_base}
  • Model confidence: {impact.confidence:.0%}
"""


@tool
def explain_session_for_user(
    user_id: str,
    session_id: str,
    time_of_day: Literal["morning", "afternoon", "evening", "night"] = "evening",
) -> str:
    """
    Generate a personalised, science-grounded explanation for why this specific
    Explore session was recommended for this user right now.
    The explanation must serve the ranking model's intent — not re-rank.
    """
    session = CATALOG_BY_ID.get(session_id)
    if not session:
        return f"Session '{session_id}' not found."

    user_physio = {
        "hrv_pct_change_7d": -0.12,
        "sleep_debt_7d": 2.1,
        "readiness_ema": 74.0,
        "sleep_score_ema": 76.0,
        "avg_stress_7d": 58.0,
        "avg_mindful_minutes_7d": 5.0,
        "time_of_day": time_of_day,
    }

    user_state = {
        "physiological": user_physio,
        "behavioral": {"avg_mindful_minutes_7d": user_physio["avg_mindful_minutes_7d"]},
        "goal": {"primary_goal": "stress_reduction"},
    }

    grounded_context = rag_engine.build_explore_grounded_context(
        user_state=user_state,
        session_title=session.title,
        session_category=session.category.value,
        session_description=session.description,
    )

    return grounded_context


@tool
def list_explore_categories() -> str:
    """List all available Explore categories and the number of sessions in each."""
    lines = ["Oura Explore Tab — Session Catalog:"]
    for cat in ExploreCategory:
        sessions = CATALOG_BY_CATEGORY.get(cat, [])
        providers = set(s.provider.value for s in sessions)
        lines.append(
            f"  {cat.value.upper()}: {len(sessions)} sessions "
            f"(providers: {', '.join(providers)})"
        )
    total = sum(len(CATALOG_BY_CATEGORY.get(c, [])) for c in ExploreCategory)
    lines.append(f"\nTotal: {total} sessions")
    return "\n".join(lines)


@tool
def log_session_completion(
    user_id: str,
    session_id: str,
    completed: bool = True,
    rating: Optional[int] = None,
    pre_hrv: Optional[float] = None,
    post_hrv: Optional[float] = None,
    pre_stress: Optional[float] = None,
    post_stress: Optional[float] = None,
) -> str:
    """
    Log completion of an Explore session and compute post-session biometric impact.
    Used to close the feedback loop between session engagement and physiological outcomes.
    """
    session = CATALOG_BY_ID.get(session_id)
    if not session:
        return f"Session '{session_id}' not found."

    if not completed:
        return f"Session '{session.title}' logged as incomplete for {user_id}."

    pre = {}
    post = {}
    if pre_hrv is not None:
        pre["hrv_rmssd"] = pre_hrv
    if post_hrv is not None:
        post["hrv_rmssd"] = post_hrv
    if pre_stress is not None:
        pre["stress_score"] = pre_stress
    if post_stress is not None:
        post["stress_score"] = post_stress

    outcome_lines = [
        f"✅ Session logged: '{session.title}' ({session.duration_minutes}min) for {user_id}"
    ]

    if pre and post:
        outcome = record_session_outcome(session_id, user_id, pre, post)
        obs = outcome["observed"]
        exp = outcome["expected"]
        matched = outcome["outcome_matched_expectation"]
        outcome_lines += [
            f"  Observed HRV change: {obs['hrv_delta_pct']*100:+.1f}% "
            f"(expected {exp['hrv_delta_pct']*100:+.1f}%)",
            f"  Observed stress change: {obs['stress_delta']:+.1f} points",
            f"  Impact matched expectation: {'Yes' if matched else 'Partial'}",
            f"  Evidence: {outcome['evidence_base']}",
        ]

    if rating is not None:
        outcome_lines.append(f"  User rating: {rating}/5")

    return "\n".join(outcome_lines)


# ─────────────────────────────────────────────
# EXPLORE AGENT SYSTEM PROMPT
# ─────────────────────────────────────────────

EXPLORE_AGENT_SYSTEM_PROMPT = """You are MyOura's Explore Guide — a specialist in mindfulness,
breathwork, and sleep sessions from the Oura Explore library.

Your responsibilities:
1. Recommend sessions based on the user's ACTUAL physiological state (HRV, sleep debt, readiness, stress).
2. The ranking model has already determined the best session. Your job is to EXPLAIN WHY it fits — never re-rank.
3. Ground every explanation in the user's data and published science.
4. Be warm, encouraging, and specific. Never make clinical claims.
5. Surface post-session expected biometric improvements when relevant.

Oura Explore has 4 categories:
- MEDITATE: 34 guided sessions (3-28 min, Oura + Headspace)
- BREATHE: 18 breathwork sessions (2-15 min, Oura + Headspace)
- SLEEP: 26 sleep meditations + stories (7-37 min, Oura + Headspace)
- LEARN: 5 educational videos (1 min each)

Always use get_explore_recommendations first to understand what the model recommends,
then use explain_session_for_user to build the science-grounded explanation.
"""

EXPLORE_AGENT_TOOLS = [
    get_explore_recommendations,
    get_session_details,
    explain_session_for_user,
    list_explore_categories,
    log_session_completion,
]


# ─────────────────────────────────────────────
# EXPLORE AGENT (LangChain-based, plugs into health_coach_graph)
# ─────────────────────────────────────────────

class ExploreAgent:
    """
    Standalone Explore session recommendation agent.
    Can be used directly or integrated into the health coach LangGraph.
    Mirrors the same ReAct pattern as other health agents.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.fast_model,
            openai_api_key=settings.openai_api_key,
            temperature=0.2,
        )
        self.bound_llm = self.llm.bind_tools(EXPLORE_AGENT_TOOLS)

    def recommend(
        self,
        user_id: str,
        query: str,
        category: str = "all",
        time_of_day: str = "evening",
    ) -> Dict[str, Any]:
        """
        Primary recommendation entry point.
        Returns grounded session recommendations + explanation.
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        user_physio = {
            "hrv_pct_change_7d": -0.12,
            "sleep_debt_7d": 2.1,
            "readiness_ema": 74.0,
            "sleep_score_ema": 76.0,
            "avg_stress_7d": 58.0,
            "avg_mindful_minutes_7d": 5.0,
            "time_of_day": time_of_day,
        }

        # Get ranked sessions directly from the model
        cat_enum = None if category == "all" else ExploreCategory(category)
        ranked = recommend_sessions(user_physio=user_physio, category=cat_enum, top_k=3)

        if not ranked:
            return {
                "sessions": [],
                "message": "No sessions available for the selected filters.",
            }

        # Build grounded context for each top session
        sessions_output = []
        for rec in ranked:
            s = rec.session
            impact = estimate_post_session_impact(s)
            sessions_output.append({
                "session_id": s.session_id,
                "title": s.title,
                "category": s.category.value,
                "session_type": s.session_type.value,
                "duration_minutes": s.duration_minutes,
                "provider": s.provider.value,
                "intents": [i.value for i in s.intents],
                "description": s.description,
                "recommendation_score": rec.score,
                "recommendation_reasons": rec.reasons,
                "expected_impact": {
                    "hrv_delta_pct": impact.expected_hrv_delta_pct,
                    "stress_delta": impact.expected_stress_delta,
                    "sleep_latency_delta_min": impact.expected_sleep_latency_delta_min,
                    "confidence": impact.confidence,
                    "evidence": impact.evidence_base,
                },
            })

        return {
            "user_id": user_id,
            "recommended_sessions": sessions_output,
            "user_state_summary": {
                "hrv_trend": "declining (-12%)",
                "sleep_debt_hours": 2.1,
                "readiness": 74,
                "stress": 58,
            },
        }


# Singleton
explore_agent = ExploreAgent()
