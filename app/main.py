"""
MyOura - FastAPI Application
Main entry point for the health intelligence platform API
"""
import os
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from loguru import logger

from config.settings import settings
from app.schemas.health_schemas import (
    ChatRequest, ChatResponse, HealthInsight,
    UserProfile, APIResponse, UserState,
    ExploreSessionResponse, ExploreRecommendation,
    ExploreRecommendRequest, SessionFeedbackRequest, SessionFeedbackResponse,
)


# ─────────────────────────────────────────────
# LIFESPAN (startup / shutdown)
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize all services on startup"""
    logger.info("🚀 Starting MyOura Health Intelligence Platform...")

    # Initialize RAG engine
    try:
        from rag.retrieval.health_rag import rag_engine
        rag_engine.initialize()
        logger.info("✅ RAG engine initialized")
    except Exception as e:
        logger.warning(f"RAG init failed (non-fatal): {e}")

    logger.info("✅ MyOura API ready!")
    yield
    logger.info("🛑 Shutting down MyOura API...")


# ─────────────────────────────────────────────
# APP INSTANCE
# ─────────────────────────────────────────────

app = FastAPI(
    title="MyOura Health Intelligence Platform",
    description="""
    AI-powered personalized health companion. 
    Transforms Oura Ring data into actionable, longitudinal health insights.
    Built with FastAPI, LangGraph, RAG, and multi-agent AI.
    """,
    version=settings.app_version,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080", "http://localhost:8501", "http://127.0.0.1:8080"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "app": "MyOura",
        "version": settings.app_version,
        "status": "healthy",
        "tagline": "Your Personal Health Intelligence Companion"
    }


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "timestamp": "now"}

from app.api.insights import router as insights_router  # noqa: E402
app.include_router(insights_router)


# ─────────────────────────────────────────────
# USER ROUTES
# ─────────────────────────────────────────────

@app.post("/api/v1/users", response_model=APIResponse, tags=["Users"])
async def create_user(profile: UserProfile):
    """Create a new user profile"""
    try:
        # In production: save to Databricks
        logger.info(f"Creating user: {profile.user_id}")
        return APIResponse(success=True, data=profile.dict(), message="User created")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/users/{user_id}", response_model=APIResponse, tags=["Users"])
async def get_user(user_id: str):
    """Get user profile and current health state"""
    try:
        from models.user_representation.user_state_model import UserRepresentationModel
        # In production: loads from Databricks
        return APIResponse(success=True, data={"user_id": user_id}, message="OK")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────
# HEALTH DATA ROUTES
# ─────────────────────────────────────────────

@app.get("/api/v1/users/{user_id}/readiness", response_model=APIResponse, tags=["Health Data"])
async def get_readiness(user_id: str):
    """Get readiness score with multi-dimensional breakdown"""
    from models.ml.health_models import readiness_scorer

    metrics = {
        "hrv_pct_change_from_baseline": -0.05,
        "last_night_sleep_score": 78,
        "activity_load_ratio": 1.1,
        "temperature_delta": 0.1,
        "resting_hr_pct_change": 0.03,
    }
    result = readiness_scorer.score(metrics)
    return APIResponse(success=True, data=result)


@app.get("/api/v1/users/{user_id}/sleep", response_model=APIResponse, tags=["Health Data"])
async def get_sleep_analysis(user_id: str, days: int = 30):
    """Get sleep history and analysis"""
    # In production: queries Databricks
    return APIResponse(
        success=True,
        data={
            "user_id": user_id,
            "period_days": days,
            "avg_sleep_score": 76,
            "avg_duration_hours": 7.2,
            "avg_deep_minutes": 82,
            "avg_rem_minutes": 98,
            "sleep_debt_7d_hours": 2.1,
        }
    )


@app.get("/api/v1/users/{user_id}/hrv", response_model=APIResponse, tags=["Health Data"])
async def get_hrv_analysis(user_id: str, days: int = 30):
    """Get HRV history, baseline, and trend"""
    return APIResponse(
        success=True,
        data={
            "user_id": user_id,
            "hrv_today_ms": 42,
            "baseline_30d_ms": 48,
            "trend": "declining",
            "pct_change_7d": -12.5,
            "recommendation": "Below baseline — choose recovery activity today",
        }
    )


@app.get("/api/v1/users/{user_id}/activity", response_model=APIResponse, tags=["Health Data"])
async def get_activity_summary(user_id: str, days: int = 7):
    """Get activity summary"""
    return APIResponse(
        success=True,
        data={
            "user_id": user_id,
            "avg_steps_7d": 8432,
            "avg_active_calories_7d": 387,
            "workout_count_7d": 3,
            "activity_score_today": 72,
        }
    )


# ─────────────────────────────────────────────
# AI INSIGHTS ROUTES
# ─────────────────────────────────────────────

@app.get("/api/v1/users/{user_id}/insights", response_model=APIResponse, tags=["AI Insights"])
async def get_health_insights(user_id: str, category: Optional[str] = None):
    """
    Get AI-generated personalized health insights.
    Uses the retrieval + LLM serving pipeline.
    """
    try:
        from langchain_openai import ChatOpenAI
        from rag.retrieval.health_rag import rag_engine

        # Mock user state (production: from Databricks)
        user_state = {
            "physiological": {
                "sleep_score_ema": 76,
                "sleep_debt_7d": 2.1,
                "hrv_baseline_30d": 48,
                "hrv_trend": "declining",
                "readiness_ema": 74,
            },
            "behavioral": {
                "avg_steps_7d": 8432,
                "avg_mindful_minutes_7d": 5,
            },
            "goal": {"primary_goal": "sleep_quality"},
            "derived": {"recovery_composite": 71},
        }

        query = f"Generate personalized health insight for {category or 'overall wellness'}"
        grounded_context = rag_engine.build_grounded_context(user_state, query)

        llm = ChatOpenAI(
            model=settings.fast_model,
            openai_api_key=settings.openai_api_key,
            temperature=0.3
        )

        from langchain_core.messages import SystemMessage, HumanMessage
        system = SystemMessage(content=f"""You are MyOura's health intelligence system.
Generate a personalized, grounded health insight based ONLY on the data provided.
Do not invent numbers. Do not make clinical claims.
Be warm, specific, and actionable.

{grounded_context}""")

        response = llm.invoke([
            system,
            HumanMessage(content=f"Give me a personalized {category or 'overall'} health insight based on my data.")
        ])

        insight = HealthInsight(
            insight_id=str(uuid.uuid4()),
            user_id=user_id,
            category=category or "overall",
            title=f"Your {category or 'Health'} Overview",
            summary=response.content[:200],
            detailed_explanation=response.content,
            recommendations=["Rest today", "Try 10-min box breathing tonight", "Aim for 8h sleep"],
            severity="good",
            confidence_score=0.82,
            data_sources=["sleep_records", "hrv_records", "activity_records"],
            llm_model=settings.fast_model,
        )
        return APIResponse(success=True, data=insight.dict())

    except Exception as e:
        logger.error(f"Insight generation failed: {e}")
        # Fallback insight
        return APIResponse(
            success=True,
            data={
                "insight_id": str(uuid.uuid4()),
                "user_id": user_id,
                "category": category or "overall",
                "title": "Your Health Overview",
                "summary": "Your sleep and recovery metrics show room for improvement this week.",
                "recommendations": ["Maintain consistent sleep schedule", "Stay hydrated", "Consider light exercise"],
                "severity": "good",
            }
        )


# ─────────────────────────────────────────────
# AI CHAT ROUTES
# ─────────────────────────────────────────────

@app.post("/api/v1/chat", response_model=ChatResponse, tags=["AI Chat"])
async def chat_with_health_coach(request: ChatRequest):
    """
    Chat with the MyOura health coach.
    Routes to specialized LangGraph agent based on message content.
    """
    try:
        from agents.health_coach.health_coach_graph import health_coach_graph
        from langchain_core.messages import HumanMessage

        # Build user state (production: from Databricks)
        user_state = {
            "physiological": {"sleep_score_ema": 76, "hrv_trend": "declining", "readiness_ema": 74},
            "behavioral": {"avg_steps_7d": 8432, "avg_mindful_minutes_7d": 5},
            "goal": {"primary_goal": "sleep_quality"},
            "derived": {"recovery_composite": 71},
        }

        initial_state = {
            "messages": [HumanMessage(content=request.message)],
            "user_id": request.user_id,
            "user_state": user_state,
            "active_agent": "general_agent",
            "tool_call_iterations": 0,
            "should_respond": True,
            "current_insight": None,
            "grounded_context": "",
        }

        final_state = health_coach_graph.invoke(initial_state)
        messages = final_state.get("messages", [])

        # Get last AI message
        ai_response = ""
        for msg in reversed(messages):
            if hasattr(msg, "content") and not hasattr(msg, "tool_calls"):
                ai_response = msg.content
                break

        return ChatResponse(
            user_id=request.user_id,
            message=ai_response or "I'm here to help with your health journey! What would you like to know?",
            agent_used=final_state.get("active_agent", "general_agent"),
            tools_called=[],
        )
    except Exception as e:
        logger.error(f"Chat error: {e}")
        return ChatResponse(
            user_id=request.user_id,
            message="I'm your MyOura health companion. Ask me about your sleep, HRV, activity, or stress!",
            agent_used="general_agent",
        )


# ─────────────────────────────────────────────
# EXPLORE ROUTES
# ─────────────────────────────────────────────

@app.get("/api/v1/explore/sessions", response_model=APIResponse, tags=["Explore"])
async def list_explore_sessions(
    category: Optional[str] = None,
    provider: Optional[str] = None,
    max_duration: Optional[int] = None,
):
    """
    List all sessions in the Explore catalog with optional filters.
    Categories: meditate, breathe, sleep, learn.
    """
    from models.explore.explore_catalog import EXPLORE_CATALOG, ExploreCategory

    sessions = EXPLORE_CATALOG
    if category:
        try:
            cat_enum = ExploreCategory(category.lower())
            sessions = [s for s in sessions if s.category == cat_enum]
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid category: {category}")

    if provider:
        sessions = [s for s in sessions if s.provider.value == provider.lower()]

    if max_duration:
        sessions = [s for s in sessions if s.duration_minutes <= max_duration]

    result = [
        {
            "session_id": s.session_id,
            "title": s.title,
            "category": s.category.value,
            "session_type": s.session_type.value,
            "duration_minutes": s.duration_minutes,
            "provider": s.provider.value,
            "intents": [i.value for i in s.intents],
            "description": s.description,
            "targets": s.targets,
        }
        for s in sessions
    ]
    return APIResponse(success=True, data={"sessions": result, "total": len(result)})


@app.post("/api/v1/explore/recommend", response_model=APIResponse, tags=["Explore"])
async def get_explore_recommendations(request: ExploreRecommendRequest):
    """
    Get personalized Explore session recommendations based on user's physiological state.

    Two-stage pipeline:
    1. Retrieve: catalog filtered by category, duration, intent
    2. Rank: score each session across HRV alignment, sleep debt, stress, time-of-day

    The LLM serving layer explains *why* the ranked sessions were chosen — it does not
    re-rank. The model's intent is preserved through the serving layer.
    """
    from models.explore.explore_catalog import (
        ExploreCategory, SessionIntent, recommend_sessions, estimate_post_session_impact
    )

    # Production: load from Databricks UserRepresentationModel
    user_physio = {
        "hrv_pct_change_7d": -0.12,
        "sleep_debt_7d": 2.1,
        "readiness_ema": 74.0,
        "sleep_score_ema": 76.0,
        "avg_stress_7d": 58.0,
        "avg_mindful_minutes_7d": 5.0,
        "time_of_day": request.time_of_day,
    }

    cat_enum = None if request.category == "all" else ExploreCategory(request.category)
    intent_enum = None
    if request.intent_filter:
        try:
            intent_enum = SessionIntent(request.intent_filter)
        except ValueError:
            pass

    ranked = recommend_sessions(
        user_physio=user_physio,
        category=cat_enum,
        intent_filter=intent_enum,
        top_k=5,
        max_duration_minutes=request.max_duration_minutes,
    )

    recommendations = []
    for rec in ranked:
        s = rec.session
        impact = estimate_post_session_impact(s)
        recommendations.append({
            "session": {
                "session_id": s.session_id,
                "title": s.title,
                "category": s.category.value,
                "session_type": s.session_type.value,
                "duration_minutes": s.duration_minutes,
                "provider": s.provider.value,
                "intents": [i.value for i in s.intents],
                "description": s.description,
                "targets": s.targets,
            },
            "recommendation_score": rec.score,
            "recommendation_reasons": rec.reasons,
            "expected_impact": {
                "hrv_delta_pct": impact.expected_hrv_delta_pct,
                "rhr_delta_bpm": impact.expected_rhr_delta_bpm,
                "stress_delta": impact.expected_stress_delta,
                "sleep_latency_delta_min": impact.expected_sleep_latency_delta_min,
                "model_confidence": impact.confidence,
                "evidence": impact.evidence_base,
            },
        })

    return APIResponse(
        success=True,
        data={
            "user_id": request.user_id,
            "recommendations": recommendations,
            "user_state_snapshot": {
                "hrv_trend": "declining (-12%)",
                "sleep_debt_hours": 2.1,
                "readiness": 74,
                "stress_score": 58,
                "time_of_day": request.time_of_day,
            },
        }
    )


@app.get("/api/v1/explore/sessions/{session_id}", response_model=APIResponse, tags=["Explore"])
async def get_session_detail(session_id: str, user_id: Optional[str] = None):
    """
    Get full details for a specific Explore session including description,
    physiological targets, expected biometric impact, and optionally a
    personalised explanation grounded in the user's current state.
    """
    from models.explore.explore_catalog import CATALOG_BY_ID, estimate_post_session_impact

    session = CATALOG_BY_ID.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    impact = estimate_post_session_impact(session)
    result = {
        "session_id": session.session_id,
        "title": session.title,
        "category": session.category.value,
        "session_type": session.session_type.value,
        "duration_minutes": session.duration_minutes,
        "provider": session.provider.value,
        "intents": [i.value for i in session.intents],
        "description": session.description,
        "targets": session.targets,
        "expected_impact": {
            "hrv_delta_pct": impact.expected_hrv_delta_pct,
            "rhr_delta_bpm": impact.expected_rhr_delta_bpm,
            "stress_delta": impact.expected_stress_delta,
            "sleep_latency_delta_min": impact.expected_sleep_latency_delta_min,
            "model_confidence": impact.confidence,
            "evidence": impact.evidence_base,
        },
    }

    # If user_id provided, add grounded personalised explanation
    if user_id:
        try:
            user_physio = {
                "hrv_pct_change_7d": -0.12,
                "sleep_debt_7d": 2.1,
                "readiness_ema": 74.0,
                "sleep_score_ema": 76.0,
                "avg_stress_7d": 58.0,
                "avg_mindful_minutes_7d": 5.0,
            }
            user_state = {"physiological": user_physio}
            grounded = rag_engine.build_explore_grounded_context(
                user_state=user_state,
                session_title=session.title,
                session_category=session.category.value,
                session_description=session.description,
            )
            result["personalised_context"] = grounded
        except Exception as e:
            logger.warning(f"Grounded context failed: {e}")

    return APIResponse(success=True, data=result)


@app.post("/api/v1/explore/sessions/{session_id}/feedback", response_model=APIResponse, tags=["Explore"])
async def submit_session_feedback(session_id: str, request: SessionFeedbackRequest):
    """
    Record session completion + pre/post biometric measurements.
    Closes the feedback loop between Explore engagement and physiological outcomes.
    Used for causal uplift modeling: did this session actually improve HRV/stress?
    """
    from models.explore.explore_catalog import CATALOG_BY_ID, record_session_outcome

    session = CATALOG_BY_ID.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")

    if not request.completed:
        return APIResponse(success=True, data={
            "session_id": session_id,
            "session_title": session.title,
            "completed": False,
            "message": "Session logged as incomplete",
        })

    pre = {}
    post = {}
    if request.pre_hrv_rmssd is not None:
        pre["hrv_rmssd"] = request.pre_hrv_rmssd
    if request.post_hrv_rmssd is not None:
        post["hrv_rmssd"] = request.post_hrv_rmssd
    if request.pre_stress_score is not None:
        pre["stress_score"] = request.pre_stress_score
    if request.post_stress_score is not None:
        post["stress_score"] = request.post_stress_score

    outcome = {}
    if pre and post:
        outcome = record_session_outcome(session_id, request.user_id, pre, post)

    return APIResponse(
        success=True,
        data={
            "session_id": session_id,
            "session_title": session.title,
            "completed": True,
            "rating": request.rating,
            "outcome": outcome,
            "message": "Session completion recorded. Outcome will inform future recommendations.",
        }
    )


# ─────────────────────────────────────────────
# EVALUATION ROUTES
# ─────────────────────────────────────────────

@app.get("/api/v1/evaluation/shadow-test", tags=["Evaluation"])
async def run_shadow_test(user_id: str):
    """Run shadow mode A/B test — compares production vs challenger ranking"""
    from evaluation.shadow_testing.shadow_tester import ShadowTester
    tester = ShadowTester()
    result = tester.run(user_id)
    return APIResponse(success=True, data=result)


@app.get("/api/v1/evaluation/kpis", tags=["Evaluation"])
async def get_kpi_dashboard():
    """
    KPI dashboard for all ML models.

    Returns live KPI metrics for:
    - HRV Forecaster (Transformer): MAE, RMSE, MAPE, directional accuracy,
      within-5ms band %, early-warning lead days, Pearson r, drift flag
    - Explore Ranker: NDCG@5, NDCG@10, MRR, Precision@3, HRV/stress delta
      match rates, Spearman ρ, completion rate, catalog coverage,
      intent alignment, 7d engagement, 28d behavior change
    - Overall status with actionable alerts

    Production: evaluators call real data loaders.
    Currently running against simulated data (50 users HRV, 40 users Explore).
    """
    from evaluation.metrics.metrics import run_kpi_dashboard
    dashboard = run_kpi_dashboard()
    return APIResponse(success=True, data=dashboard.summary())


@app.get("/api/v1/evaluation/kpis/hrv-forecaster", tags=["Evaluation"])
async def get_hrv_forecaster_kpis():
    """
    Detailed KPI breakdown for the Transformer HRV Forecaster.

    Includes per-metric thresholds and alert conditions so you can
    wire this directly into a monitoring/alerting pipeline.
    """
    from evaluation.metrics.metrics import HRVForecasterEvaluator
    evaluator = HRVForecasterEvaluator()
    kpis = evaluator.simulate_evaluation(n_users=50)
    return APIResponse(
        success=True,
        data={
            "kpis": {
                "mae_ms":                  kpis.mae_ms,
                "rmse_ms":                 kpis.rmse_ms,
                "mape_pct":                kpis.mape_pct,
                "directional_accuracy":    kpis.directional_accuracy,
                "within_5ms_band_pct":     kpis.within_5ms_band_pct,
                "early_warning_lead_days": kpis.early_warning_lead_days,
                "pearson_r":               kpis.pearson_r,
                "rank_correlation":        kpis.rank_correlation,
                "drift_flag":              kpis.drift_flag,
                "n_samples":               kpis.n_samples,
            },
            "thresholds": kpis.thresholds,
            "alerts":     kpis.alerts(),
            "status":     "🔴 ALERT" if kpis.alerts() else "🟢 OK",
            "description": {
                "mae_ms":               "Mean Absolute Error in ms. Target < 5ms",
                "directional_accuracy": "% of days where predicted HRV trend direction is correct. Target > 75% — drives train/rest decisions",
                "within_5ms_band_pct":  "% of predictions within ±5ms of actual HRV (clinically acceptable error). Target > 70%",
                "early_warning_lead_days": "Avg days the model warns of HRV drop before it actually occurs. Positive = proactive",
                "pearson_r":            "Correlation between predicted and actual HRV series. Target > 0.80",
                "drift_flag":           "True if current MAE is >20% worse than production baseline — triggers retraining alert",
            },
        }
    )


@app.get("/api/v1/evaluation/kpis/explore-ranker", tags=["Evaluation"])
async def get_explore_ranker_kpis():
    """
    Detailed KPI breakdown for the Explore session recommendation ranker.

    Covers offline ranking quality + online outcome metrics + business KPIs.
    """
    from evaluation.metrics.metrics import ExploreRankerEvaluator
    evaluator = ExploreRankerEvaluator()
    kpis = evaluator.simulate_evaluation(n_users=40)
    return APIResponse(
        success=True,
        data={
            "ranking_quality": {
                "ndcg_at_5":     kpis.ndcg_at_5,
                "ndcg_at_10":    kpis.ndcg_at_10,
                "mrr":           kpis.mrr,
                "precision_at_3":kpis.precision_at_3,
            },
            "outcome_metrics": {
                "hrv_delta_match_rate":    kpis.hrv_delta_match_rate,
                "stress_delta_match_rate": kpis.stress_delta_match_rate,
                "outcome_spearman_rho":    kpis.outcome_spearman_rho,
                "session_completion_rate": kpis.session_completion_rate,
            },
            "coverage_and_diversity": {
                "catalog_coverage_pct":       kpis.catalog_coverage_pct,
                "intent_alignment_rate":      kpis.intent_alignment_rate,
                "repeat_recommendation_rate": kpis.repeat_recommendation_rate,
            },
            "business_kpis": {
                "engagement_rate_7d":       kpis.engagement_rate_7d,
                "behavior_change_rate_28d": kpis.behavior_change_rate_28d,
                "n_users":                  kpis.n_users,
            },
            "thresholds": kpis.thresholds,
            "alerts":     kpis.alerts(),
            "status":     "🔴 ALERT" if kpis.alerts() else "🟢 OK",
            "description": {
                "ndcg_at_5":               "Normalized Discounted Cumulative Gain at 5. Best sessions ranked highest? Target > 0.75",
                "mrr":                     "Mean Reciprocal Rank. Position of first genuinely helpful session. Target > 0.70",
                "hrv_delta_match_rate":     "% where observed HRV direction after session matches what the model predicted. Target > 65%",
                "outcome_spearman_rho":    "Spearman ρ between recommendation score and actual biometric improvement",
                "intent_alignment_rate":   "% of top-1 recommendations whose intent matches user's time-of-day. Target > 80%",
                "behavior_change_rate_28d":"Users with improved HRV trend after 4 weeks of Explore usage — the ultimate north-star metric",
            },
        }
    )


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=settings.app_port, reload=settings.debug)
