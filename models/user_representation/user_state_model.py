"""
MyOura - User Representation Model
Builds rich longitudinal user state for the personalization engine.
Mirrors Ditto's user-analysis pipeline architecture.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from loguru import logger
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import json


@dataclass
class PhysiologicalLayer:
    """Layer 1: Raw physiological signals (updated nightly)"""
    sleep_debt_7d: float = 0.0          # hours below 7.5h target
    sleep_score_ema: float = 75.0       # exponential moving average
    hrv_baseline_30d: float = 50.0      # ms
    hrv_trend: str = "stable"           # improving / declining / stable
    hrv_pct_change_7d: float = 0.0      # % change from 30d baseline
    resting_hr_baseline: float = 60.0   # bpm
    resting_hr_trend: str = "stable"
    readiness_ema: float = 75.0
    temperature_trend: float = 0.0      # running delta from baseline
    respiratory_rate_avg: float = 15.0


@dataclass
class BehavioralLayer:
    """Layer 2: Behavioral patterns (updated on interaction)"""
    avg_steps_7d: float = 8000.0
    avg_active_cal_7d: float = 400.0
    workout_frequency_7d: int = 3
    preferred_workout_types: List[str] = field(default_factory=list)
    avg_bedtime_hour: float = 23.0      # decimal hour
    avg_wake_hour: float = 7.0
    sleep_schedule_consistency: float = 0.7  # 0–1
    avg_mindful_minutes_7d: float = 10.0
    insights_engaged: int = 0           # how many AI insights acted on
    intervention_response_rate: float = 0.5  # % of recommendations followed


@dataclass
class GoalLayer:
    """Layer 3: Goals and preferences (semi-permanent)"""
    primary_goal: str = "sleep_quality"
    secondary_goals: List[str] = field(default_factory=list)
    must_not_show: List[str] = field(default_factory=list)   # topics to avoid
    preferred_insight_style: str = "balanced"  # direct / gentle / data-heavy
    health_conditions: List[str] = field(default_factory=list)
    medications: List[str] = field(default_factory=list)


@dataclass
class IdentityLayer:
    """Layer 4: Stable identity signals (slow-changing)"""
    age: int = 30
    sex: str = "other"
    chronotype: str = "intermediate"
    bmi: float = 22.5
    life_phase: str = "adult"  # student / new_parent / senior / etc.


class UserRepresentationModel:
    """
    Builds and maintains rich longitudinal user state.
    Used as input to the personalization & retrieval engine.

    Architecture inspired by Ditto's 5-dimension user analysis pipeline.
    """

    OPTIMAL_SLEEP_HOURS = 7.5
    EMA_ALPHA = 0.3  # smoothing factor (higher = more weight on recent)

    def __init__(self):
        self.scaler = StandardScaler()
        self._representations: Dict[str, Dict] = {}

    def build_user_state(
        self,
        user_id: str,
        profile: Dict[str, Any],
        sleep_df: pd.DataFrame,
        hrv_df: pd.DataFrame,
        activity_df: pd.DataFrame,
        readiness_df: pd.DataFrame,
        stress_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Build the complete longitudinal user state from raw data.
        Returns a dict suitable for the personalization engine.
        """
        logger.info(f"Building user state for {user_id}")

        physio = self._build_physiological_layer(sleep_df, hrv_df, readiness_df)
        behavioral = self._build_behavioral_layer(activity_df, sleep_df, stress_df)
        goal = self._build_goal_layer(profile)
        identity = self._build_identity_layer(profile)

        state = {
            "user_id": user_id,
            "computed_at": datetime.utcnow().isoformat(),
            "physiological": physio.__dict__,
            "behavioral": behavioral.__dict__,
            "goal": goal.__dict__,
            "identity": identity.__dict__,
            # Derived features for the ranking engine
            "derived": self._compute_derived_features(physio, behavioral, goal, identity),
            # Embedding vector (for vector similarity search)
            "embedding": self._compute_state_embedding(physio, behavioral, goal, identity),
        }

        self._representations[user_id] = state
        return state

    def _build_physiological_layer(
        self, sleep_df: pd.DataFrame, hrv_df: pd.DataFrame, readiness_df: pd.DataFrame
    ) -> PhysiologicalLayer:
        layer = PhysiologicalLayer()

        if not sleep_df.empty:
            # Sleep debt: sum of (target - actual) over last 7 days
            recent_sleep = sleep_df.head(7)
            actual_hours = recent_sleep["time_asleep_minutes"].sum() / 60
            target_hours = self.OPTIMAL_SLEEP_HOURS * len(recent_sleep)
            layer.sleep_debt_7d = max(0, target_hours - actual_hours)

            # EMA of sleep score
            scores = sleep_df["sleep_score"].values.astype(float)
            layer.sleep_score_ema = self._ema(scores, self.EMA_ALPHA)

        if not hrv_df.empty:
            hrv_df = hrv_df.sort_values("date")
            layer.hrv_baseline_30d = float(hrv_df["hrv_rmssd"].mean())
            recent_7d = hrv_df.tail(7)["hrv_rmssd"].mean()
            pct_change = (recent_7d - layer.hrv_baseline_30d) / max(1, layer.hrv_baseline_30d)
            layer.hrv_pct_change_7d = float(pct_change)
            if pct_change > 0.05:
                layer.hrv_trend = "improving"
            elif pct_change < -0.05:
                layer.hrv_trend = "declining"
            else:
                layer.hrv_trend = "stable"

        if not readiness_df.empty:
            scores = readiness_df["readiness_score"].values.astype(float)
            layer.readiness_ema = self._ema(scores, self.EMA_ALPHA)
            if "resting_heart_rate" in readiness_df.columns:
                layer.resting_hr_baseline = float(readiness_df["resting_heart_rate"].mean())

        return layer

    def _build_behavioral_layer(
        self, activity_df: pd.DataFrame, sleep_df: pd.DataFrame, stress_df: pd.DataFrame
    ) -> BehavioralLayer:
        layer = BehavioralLayer()

        if not activity_df.empty:
            recent = activity_df.head(7)
            layer.avg_steps_7d = float(recent["steps"].mean())
            layer.avg_active_cal_7d = float(recent["active_calories"].mean())

        if not sleep_df.empty:
            # Extract bedtime/wake patterns
            if "start_time" in sleep_df.columns:
                bedtimes = pd.to_datetime(sleep_df["start_time"]).dt.hour
                layer.avg_bedtime_hour = float(bedtimes.mean())
                layer.sleep_schedule_consistency = float(1 - (bedtimes.std() / 3))

        if not stress_df.empty:
            layer.avg_mindful_minutes_7d = float(stress_df.head(7)["mindful_minutes"].mean())

        return layer

    def _build_goal_layer(self, profile: Dict) -> GoalLayer:
        return GoalLayer(
            primary_goal=profile.get("primary_goal", "sleep_quality"),
            secondary_goals=profile.get("secondary_goals", []),
            health_conditions=profile.get("health_conditions", []),
            medications=profile.get("medications", []),
        )

    def _build_identity_layer(self, profile: Dict) -> IdentityLayer:
        dob = profile.get("date_of_birth")
        age = 30
        if dob:
            from datetime import date
            if isinstance(dob, str):
                dob = date.fromisoformat(dob)
            age = (date.today() - dob).days // 365

        h = profile.get("height_cm", 170) / 100
        w = profile.get("weight_kg", 70)
        bmi = w / (h * h)

        return IdentityLayer(
            age=age,
            sex=profile.get("sex", "other"),
            chronotype=profile.get("chronotype", "intermediate"),
            bmi=round(bmi, 1),
        )

    def _compute_derived_features(
        self, physio: PhysiologicalLayer, behavioral: BehavioralLayer,
        goal: GoalLayer, identity: IdentityLayer
    ) -> Dict[str, Any]:
        """Derived features used directly by the ranking engine"""
        return {
            # Sleep quality composite
            "sleep_quality_composite": (
                physio.sleep_score_ema * 0.5 +
                (1 - min(1, physio.sleep_debt_7d / 7)) * 50
            ),
            # Recovery composite
            "recovery_composite": (
                physio.readiness_ema * 0.6 +
                (physio.hrv_pct_change_7d + 0.2) * 100 * 0.4
            ),
            # Activity level
            "activity_level": min(1.0, behavioral.avg_steps_7d / 10000),
            # Stress load
            "high_stress_flag": behavioral.avg_mindful_minutes_7d < 5,
            # Lifestyle regularity
            "schedule_consistency": behavioral.sleep_schedule_consistency,
            # Age-adjusted HRV (HRV declines with age)
            "age_adjusted_hrv": physio.hrv_baseline_30d / max(1, (80 - identity.age) / 40),
        }

    def _compute_state_embedding(
        self, physio: PhysiologicalLayer, behavioral: BehavioralLayer,
        goal: GoalLayer, identity: IdentityLayer
    ) -> List[float]:
        """
        Compute a numerical embedding of user state for vector similarity search.
        Enables finding similar users for collaborative signal.
        """
        # 20-dimensional state vector
        vec = [
            physio.sleep_score_ema / 100,
            min(1, physio.sleep_debt_7d / 14),
            physio.hrv_pct_change_7d,
            physio.readiness_ema / 100,
            physio.temperature_trend,
            min(1, behavioral.avg_steps_7d / 15000),
            min(1, behavioral.avg_active_cal_7d / 800),
            behavioral.workout_frequency_7d / 7,
            behavioral.sleep_schedule_consistency,
            behavioral.avg_mindful_minutes_7d / 60,
            behavioral.intervention_response_rate,
            # Goal encoding (one-hot-ish)
            1.0 if goal.primary_goal == "sleep_quality" else 0.0,
            1.0 if goal.primary_goal == "fitness" else 0.0,
            1.0 if goal.primary_goal == "stress_reduction" else 0.0,
            1.0 if goal.primary_goal == "heart_health" else 0.0,
            # Identity
            min(1, identity.age / 80),
            1.0 if identity.sex == "female" else 0.0,
            1.0 if identity.chronotype == "morning" else 0.0,
            1.0 if identity.chronotype == "evening" else 0.0,
            min(1, (identity.bmi - 18) / 22),  # normalized BMI
        ]
        return [round(float(v), 4) for v in vec]

    @staticmethod
    def _ema(values: np.ndarray, alpha: float = 0.3) -> float:
        """Exponential moving average"""
        if len(values) == 0:
            return 0.0
        ema = values[0]
        for v in values[1:]:
            ema = alpha * v + (1 - alpha) * ema
        return round(float(ema), 2)

    def get_user_state(self, user_id: str) -> Optional[Dict]:
        return self._representations.get(user_id)

    def find_similar_users(
        self, user_id: str, all_user_ids: List[str], top_k: int = 10
    ) -> List[Dict]:
        """
        Find similar users by embedding cosine similarity.
        Used for collaborative filtering signals.
        """
        from numpy.linalg import norm

        target = self._representations.get(user_id)
        if not target:
            return []

        target_vec = np.array(target["embedding"])
        similarities = []

        for uid in all_user_ids:
            if uid == user_id:
                continue
            rep = self._representations.get(uid)
            if not rep:
                continue
            candidate_vec = np.array(rep["embedding"])
            # Cosine similarity
            sim = float(np.dot(target_vec, candidate_vec) / (norm(target_vec) * norm(candidate_vec) + 1e-8))
            similarities.append({"user_id": uid, "similarity": round(sim, 4)})

        return sorted(similarities, key=lambda x: x["similarity"], reverse=True)[:top_k]
