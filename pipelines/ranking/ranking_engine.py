"""
MyOura - Personalization Ranking Pipeline
Two-stage retrieve-then-rank for health interventions.
Mirrors Ditto's 6-dimension scoring pattern adapted for health.
"""
from __future__ import annotations
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from loguru import logger


# ─────────────────────────────────────────────
# INTERVENTION CATALOG
# ─────────────────────────────────────────────

INTERVENTION_CATALOG = [
    {"id": "consistent_bedtime",     "category": "sleep",    "title": "Set a consistent bedtime",        "difficulty": "easy"},
    {"id": "earlier_bedtime",         "category": "sleep",    "title": "Move bedtime 30 min earlier",     "difficulty": "medium"},
    {"id": "no_screens_1h",           "category": "sleep",    "title": "Screen-free hour before bed",     "difficulty": "medium"},
    {"id": "cool_bedroom",            "category": "sleep",    "title": "Cool bedroom to 67°F",            "difficulty": "easy"},
    {"id": "morning_light",           "category": "sleep",    "title": "Morning light exposure (10 min)", "difficulty": "easy"},
    {"id": "zone2_cardio_20min",      "category": "activity", "title": "Zone 2 walk/jog (20 min)",        "difficulty": "easy"},
    {"id": "strength_training",       "category": "activity", "title": "Strength session (2x/week)",      "difficulty": "medium"},
    {"id": "break_sedentary",         "category": "activity", "title": "Move every 45 min",               "difficulty": "easy"},
    {"id": "box_breathing",           "category": "stress",   "title": "Box breathing (4-4-4-4, 10 min)", "difficulty": "easy"},
    {"id": "mindfulness_10min",       "category": "stress",   "title": "10-min mindfulness session",      "difficulty": "easy"},
    {"id": "rest_day",                "category": "recovery", "title": "Full rest or gentle yoga",        "difficulty": "easy"},
    {"id": "hydration_boost",         "category": "metabolic","title": "Drink 8+ glasses water today",    "difficulty": "easy"},
    {"id": "caffeine_cutoff_2pm",     "category": "sleep",    "title": "No caffeine after 2pm",           "difficulty": "medium"},
    {"id": "protein_priority",        "category": "metabolic","title": "Prioritize protein (1.6g/kg)",    "difficulty": "medium"},
    {"id": "cold_exposure",           "category": "recovery", "title": "Cold shower (30-60 sec)",         "difficulty": "hard"},
]


# ─────────────────────────────────────────────
# SCORING DIMENSIONS
# ─────────────────────────────────────────────

@dataclass
class InterventionScore:
    intervention_id: str
    hrv_alignment: float = 0.0       # matches current HRV state
    sleep_alignment: float = 0.0     # addresses sleep needs
    goal_alignment: float = 0.0      # matches user primary goal
    readiness_alignment: float = 0.0 # appropriate for today's readiness
    effort_fit: float = 0.0          # appropriate difficulty for user
    composite: float = 0.0
    reasoning: str = ""

    WEIGHTS = {
        "hrv_alignment": 0.25,
        "sleep_alignment": 0.25,
        "goal_alignment": 0.20,
        "readiness_alignment": 0.20,
        "effort_fit": 0.10,
    }

    def compute_composite(self):
        self.composite = round(sum(
            getattr(self, dim) * w for dim, w in self.WEIGHTS.items()
        ), 4)
        return self.composite


# ─────────────────────────────────────────────
# RANKING ENGINE
# ─────────────────────────────────────────────

class HealthRankingEngine:
    """
    Multi-dimensional ranking engine for health interventions.
    Stage 1: Retrieval (filter by category + user state)
    Stage 2: Rank (score each intervention across 5 dimensions in parallel)

    Mirrors Ditto's allSettled 6-dimension scoring pattern.
    """

    def rank(
        self,
        user_features: Dict[str, Any],
        top_k: int = 3,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Full retrieve-then-rank pipeline.
        Returns top_k ranked interventions with score breakdowns.
        """
        # Stage 1: Retrieve candidates
        candidates = self._retrieve(user_features, category_filter)
        if not candidates:
            return []

        # Stage 2: Score each dimension in parallel (allSettled pattern)
        scored = []
        for intervention in candidates:
            score = self._score_intervention(intervention, user_features)
            score.compute_composite()
            scored.append({
                "intervention_id": intervention["id"],
                "title": intervention["title"],
                "category": intervention["category"],
                "composite_score": score.composite,
                "breakdown": {
                    "hrv_alignment": round(score.hrv_alignment, 3),
                    "sleep_alignment": round(score.sleep_alignment, 3),
                    "goal_alignment": round(score.goal_alignment, 3),
                    "readiness_alignment": round(score.readiness_alignment, 3),
                    "effort_fit": round(score.effort_fit, 3),
                },
                "reasoning": score.reasoning,
            })

        ranked = sorted(scored, key=lambda x: x["composite_score"], reverse=True)
        return ranked[:top_k]

    def _retrieve(
        self, features: Dict, category_filter: Optional[str]
    ) -> List[Dict]:
        """Stage 1: fast candidate filtering"""
        candidates = INTERVENTION_CATALOG.copy()

        # Hard filter: if HRV is very low, only surface recovery interventions
        if features.get("hrv_pct_change", 0) < -0.20:
            candidates = [c for c in candidates if c["category"] in ("recovery", "stress", "sleep")]

        # Category filter
        if category_filter:
            candidates = [c for c in candidates if c["category"] == category_filter]

        return candidates

    def _score_intervention(
        self, intervention: Dict, f: Dict
    ) -> InterventionScore:
        """Score one intervention across all 5 dimensions"""
        score = InterventionScore(intervention_id=intervention["id"])
        cat = intervention["category"]
        hrv_pct = f.get("hrv_pct_change", 0)
        sleep_debt = f.get("sleep_debt_7d", 0)
        readiness = f.get("readiness_ema", 75)
        primary_goal = f.get("primary_goal", "sleep_quality")
        stress = f.get("avg_stress_7d", 40)

        # HRV alignment: recovery/stress interventions rank higher when HRV is low
        if cat in ("recovery", "stress"):
            score.hrv_alignment = max(0, min(1, 0.5 + (0 - hrv_pct) / 1.0))
        elif cat == "activity":
            score.hrv_alignment = max(0, min(1, 0.5 + hrv_pct / 1.0))
        else:
            score.hrv_alignment = 0.6

        # Sleep alignment: sleep interventions rank higher when sleep debt is high
        if cat == "sleep":
            score.sleep_alignment = min(1.0, 0.4 + sleep_debt / 10)
        else:
            score.sleep_alignment = max(0.2, 0.6 - sleep_debt / 20)

        # Goal alignment
        goal_cat_map = {
            "sleep_quality": "sleep", "fitness": "activity",
            "stress_reduction": "stress", "heart_health": "recovery",
            "longevity": "activity", "metabolic_health": "metabolic",
        }
        target_cat = goal_cat_map.get(primary_goal, "sleep")
        score.goal_alignment = 0.9 if cat == target_cat else 0.4

        # Readiness alignment: intense activity only when readiness > 70
        if cat == "activity" and intervention.get("difficulty") == "hard":
            score.readiness_alignment = readiness / 100
        elif cat == "recovery" and readiness < 60:
            score.readiness_alignment = 0.9
        else:
            score.readiness_alignment = 0.6

        # Effort fit: easier interventions rank higher when stress is high
        difficulty_score = {"easy": 1.0, "medium": 0.7, "hard": 0.4}
        diff = difficulty_score.get(intervention.get("difficulty", "easy"), 0.7)
        if stress > 65:
            score.effort_fit = diff  # prefer easy when stressed
        else:
            score.effort_fit = 0.7  # neutral

        # Build reasoning
        reasons = []
        if score.hrv_alignment > 0.7:
            reasons.append(f"HRV {'recovery' if hrv_pct < 0 else 'enhancement'} aligned")
        if score.sleep_alignment > 0.7:
            reasons.append(f"{sleep_debt:.1f}h sleep debt addressed")
        if score.goal_alignment > 0.8:
            reasons.append(f"matches your {primary_goal} goal")
        score.reasoning = "; ".join(reasons) if reasons else "general wellness recommendation"

        return score


# Singleton
ranking_engine = HealthRankingEngine()
