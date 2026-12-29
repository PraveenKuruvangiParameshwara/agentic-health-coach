"""
MyOura - Feature Engineering Pipeline
Transforms raw Databricks health data into ML-ready features.
Computes rolling stats, sleep debt, HRV baselines, and user embeddings.
"""
import numpy as np
import pandas as pd
from datetime import date, timedelta
from typing import Dict, Any, Optional
from loguru import logger


class HealthFeatureEngineer:
    """
    Computes all features needed by the personalization engine.
    Input: raw DataFrames from Databricks tables.
    Output: feature dict ready for ML models and the ranking engine.
    """

    SLEEP_TARGET_HOURS = 7.5
    EMA_ALPHA = 0.3

    def build_features(
        self,
        user_id: str,
        sleep_df: pd.DataFrame,
        hrv_df: pd.DataFrame,
        activity_df: pd.DataFrame,
        readiness_df: pd.DataFrame,
        stress_df: pd.DataFrame,
        profile: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build the complete feature set for a user"""
        features = {"user_id": user_id}
        features.update(self._sleep_features(sleep_df))
        features.update(self._hrv_features(hrv_df))
        features.update(self._activity_features(activity_df))
        features.update(self._readiness_features(readiness_df))
        features.update(self._stress_features(stress_df))
        features.update(self._profile_features(profile))
        features.update(self._derived_features(features))
        return features

    def _sleep_features(self, df: pd.DataFrame) -> Dict:
        if df.empty:
            return {"sleep_score_ema": 70.0, "sleep_debt_7d": 0.0,
                    "avg_deep_minutes_7d": 80.0, "avg_rem_minutes_7d": 90.0,
                    "sleep_efficiency_avg": 0.85, "sleep_consistency": 0.7}

        df = df.sort_values("date", ascending=True)
        scores = df["sleep_score"].values.astype(float)
        sleep_hours = df["time_asleep_minutes"].values / 60

        # Exponential moving average
        ema = scores[0]
        for s in scores[1:]:
            ema = self.EMA_ALPHA * s + (1 - self.EMA_ALPHA) * ema

        # Sleep debt (last 7 days)
        recent = df.tail(7)
        actual = recent["time_asleep_minutes"].sum() / 60
        target = self.SLEEP_TARGET_HOURS * len(recent)
        sleep_debt = max(0.0, target - actual)

        # Stage averages
        avg_deep = df.tail(7)["deep_minutes"].mean() if "deep_minutes" in df.columns else 80.0
        avg_rem = df.tail(7)["rem_minutes"].mean() if "rem_minutes" in df.columns else 90.0

        # Sleep schedule consistency (std of bedtime hours — lower = more consistent)
        consistency = 0.7
        if "start_time" in df.columns:
            try:
                bedtimes = pd.to_datetime(df["start_time"]).dt.hour
                std = bedtimes.std()
                consistency = max(0.0, min(1.0, 1 - std / 4))
            except Exception:
                pass

        return {
            "sleep_score_ema": round(float(ema), 2),
            "sleep_debt_7d": round(float(sleep_debt), 2),
            "avg_deep_minutes_7d": round(float(avg_deep), 1),
            "avg_rem_minutes_7d": round(float(avg_rem), 1),
            "sleep_efficiency_avg": round(float(df.tail(7).get("sleep_efficiency", pd.Series([0.85])).mean()), 3),
            "sleep_consistency": round(float(consistency), 3),
        }

    def _hrv_features(self, df: pd.DataFrame) -> Dict:
        if df.empty:
            return {"hrv_baseline_30d": 50.0, "hrv_7d_avg": 50.0,
                    "hrv_trend": "stable", "hrv_pct_change": 0.0}

        df = df.sort_values("date")
        baseline = float(df["hrv_rmssd"].mean())
        avg_7d = float(df.tail(7)["hrv_rmssd"].mean())
        pct = (avg_7d - baseline) / max(1, baseline)
        trend = "improving" if pct > 0.05 else "declining" if pct < -0.05 else "stable"

        return {
            "hrv_baseline_30d": round(baseline, 1),
            "hrv_7d_avg": round(avg_7d, 1),
            "hrv_trend": trend,
            "hrv_pct_change": round(pct * 100, 2),
        }

    def _activity_features(self, df: pd.DataFrame) -> Dict:
        if df.empty:
            return {"avg_steps_7d": 7000.0, "avg_active_cal_7d": 350.0,
                    "workout_days_7d": 3, "activity_score_ema": 65.0}

        df = df.sort_values("date")
        recent = df.tail(7)
        return {
            "avg_steps_7d": round(float(recent["steps"].mean()), 0),
            "avg_active_cal_7d": round(float(recent["active_calories"].mean()), 1),
            "workout_days_7d": int(recent["activity_score"].ge(60).sum()),
            "activity_score_ema": round(float(df["activity_score"].ewm(span=7).mean().iloc[-1]), 2),
        }

    def _readiness_features(self, df: pd.DataFrame) -> Dict:
        if df.empty:
            return {"readiness_ema": 72.0, "resting_hr_baseline": 60.0}

        df = df.sort_values("date")
        ema = float(df["readiness_score"].ewm(span=7).mean().iloc[-1])
        rhr = float(df["resting_heart_rate"].mean()) if "resting_heart_rate" in df.columns else 60.0
        return {"readiness_ema": round(ema, 2), "resting_hr_baseline": round(rhr, 1)}

    def _stress_features(self, df: pd.DataFrame) -> Dict:
        if df.empty:
            return {"avg_stress_7d": 40.0, "avg_mindful_7d": 10.0}
        recent = df.tail(7)
        return {
            "avg_stress_7d": round(float(recent["stress_score"].mean()), 1),
            "avg_mindful_7d": round(float(recent["mindful_minutes"].mean()), 1),
        }

    def _profile_features(self, profile: Dict) -> Dict:
        dob = profile.get("date_of_birth")
        try:
            if dob is None:
                raise ValueError("no date_of_birth")
            if isinstance(dob, str):
                from datetime import date
                dob = date.fromisoformat(dob)
            age = (date.today() - dob).days // 365
        except Exception:
            age = 35
        h = profile.get("height_cm", 170) / 100
        w = profile.get("weight_kg", 70)
        return {
            "age": age,
            "sex": profile.get("sex", "other"),
            "bmi": round(w / (h * h), 1),
            "chronotype": profile.get("chronotype", "intermediate"),
            "primary_goal": profile.get("primary_goal", "sleep_quality"),
        }

    def _derived_features(self, f: Dict) -> Dict:
        """Compute derived composite features used by ranking engine"""
        return {
            "recovery_composite": round(
                f.get("readiness_ema", 72) * 0.5 +
                (50 + f.get("hrv_pct_change", 0)) * 0.5, 1
            ),
            "sleep_quality_composite": round(
                f.get("sleep_score_ema", 70) * 0.6 +
                (1 - min(1, f.get("sleep_debt_7d", 0) / 10)) * 40, 1
            ),
            "activity_level_normalized": round(min(1.0, f.get("avg_steps_7d", 7000) / 10000), 3),
            "high_stress_flag": bool(f.get("avg_stress_7d", 40) > 60),
        }


feature_engineer = HealthFeatureEngineer()
