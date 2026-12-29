"""
Tests: pipelines/feature_engineering/feature_engineer.py
Covers HealthFeatureEngineer — all feature layers and derived features.
"""
import pytest
import numpy as np
import pandas as pd
from datetime import date, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pipelines.feature_engineering.feature_engineer import HealthFeatureEngineer


@pytest.fixture
def engineer():
    return HealthFeatureEngineer()


@pytest.fixture
def sleep_df():
    dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
    return pd.DataFrame({
        "date": dates,
        "sleep_score": [78] * 30,
        "time_asleep_minutes": [450.0] * 30,
        "deep_minutes": [90.0] * 30,
        "rem_minutes": [100.0] * 30,
        "sleep_efficiency": [0.90] * 30,
        "start_time": ["2024-01-15 23:00:00"] * 30,
    })


@pytest.fixture
def hrv_df():
    dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
    return pd.DataFrame({
        "date": dates,
        "hrv_rmssd": [50.0] * 30,
    })


@pytest.fixture
def activity_df():
    dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
    return pd.DataFrame({
        "date": dates,
        "steps": [8500] * 30,
        "active_calories": [390.0] * 30,
        "activity_score": [72] * 30,
    })


@pytest.fixture
def readiness_df():
    dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
    return pd.DataFrame({
        "date": dates,
        "readiness_score": [76.0] * 30,
        "resting_heart_rate": [57.0] * 30,
    })


@pytest.fixture
def stress_df():
    dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
    return pd.DataFrame({
        "date": dates,
        "stress_score": [42.0] * 30,
        "mindful_minutes": [12.0] * 30,
    })


@pytest.fixture
def profile():
    return {
        "date_of_birth": "1990-03-15",
        "sex": "female",
        "height_cm": 165.0,
        "weight_kg": 62.0,
        "primary_goal": "sleep_quality",
        "chronotype": "evening",
    }


# ─────────────────────────────────────────────
# BUILD FEATURES (integration)
# ─────────────────────────────────────────────

class TestBuildFeatures:

    def test_returns_dict(self, engineer, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile):
        result = engineer.build_features(
            "user_001", sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
        )
        assert isinstance(result, dict)

    def test_user_id_preserved(self, engineer, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile):
        result = engineer.build_features(
            "user_test", sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
        )
        assert result["user_id"] == "user_test"

    def test_all_feature_groups_present(self, engineer, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile):
        result = engineer.build_features(
            "u1", sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
        )
        # Sleep
        assert "sleep_score_ema" in result
        assert "sleep_debt_7d" in result
        # HRV
        assert "hrv_baseline_30d" in result
        assert "hrv_trend" in result
        # Activity
        assert "avg_steps_7d" in result
        # Readiness
        assert "readiness_ema" in result
        # Stress
        assert "avg_stress_7d" in result
        # Profile
        assert "age" in result
        assert "bmi" in result
        # Derived
        assert "recovery_composite" in result

    def test_empty_dfs_return_defaults(self, engineer, profile):
        empty = pd.DataFrame()
        result = engineer.build_features("u1", empty, empty, empty, empty, empty, profile)
        assert result["sleep_score_ema"] == 70.0
        assert result["sleep_debt_7d"] == 0.0
        assert result["hrv_baseline_30d"] == 50.0


# ─────────────────────────────────────────────
# SLEEP FEATURES
# ─────────────────────────────────────────────

class TestSleepFeatures:

    def test_ema_computed(self, engineer, sleep_df):
        result = engineer._sleep_features(sleep_df)
        assert "sleep_score_ema" in result
        assert 60 <= result["sleep_score_ema"] <= 100

    def test_sleep_debt_zero_for_adequate_sleep(self, engineer):
        """7.5h per night = zero debt"""
        dates = [date.today() - timedelta(days=7 - i) for i in range(7)]
        df = pd.DataFrame({
            "date": dates,
            "sleep_score": [80] * 7,
            "time_asleep_minutes": [450.0] * 7,  # 7.5h exactly
            "deep_minutes": [90.0] * 7,
            "rem_minutes": [100.0] * 7,
            "sleep_efficiency": [0.90] * 7,
            "start_time": ["2024-01-15 23:00:00"] * 7,
        })
        result = engineer._sleep_features(df)
        assert result["sleep_debt_7d"] == 0.0

    def test_sleep_debt_positive_for_short_sleep(self, engineer):
        dates = [date.today() - timedelta(days=7 - i) for i in range(7)]
        df = pd.DataFrame({
            "date": dates,
            "sleep_score": [60] * 7,
            "time_asleep_minutes": [360.0] * 7,  # 6h — 1.5h short
            "deep_minutes": [70.0] * 7,
            "rem_minutes": [80.0] * 7,
            "sleep_efficiency": [0.80] * 7,
            "start_time": ["2024-01-15 23:30:00"] * 7,
        })
        result = engineer._sleep_features(df)
        assert result["sleep_debt_7d"] > 0

    def test_consistency_is_between_0_and_1(self, engineer, sleep_df):
        result = engineer._sleep_features(sleep_df)
        assert 0.0 <= result["sleep_consistency"] <= 1.0

    def test_empty_df_returns_defaults(self, engineer):
        result = engineer._sleep_features(pd.DataFrame())
        assert result["sleep_score_ema"] == 70.0
        assert result["sleep_debt_7d"] == 0.0


# ─────────────────────────────────────────────
# HRV FEATURES
# ─────────────────────────────────────────────

class TestHRVFeatures:

    def test_baseline_computed(self, engineer, hrv_df):
        result = engineer._hrv_features(hrv_df)
        assert abs(result["hrv_baseline_30d"] - 50.0) < 0.5

    def test_trend_stable_for_flat_series(self, engineer):
        dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
        df = pd.DataFrame({"date": dates, "hrv_rmssd": [50.0] * 30})
        result = engineer._hrv_features(df)
        assert result["hrv_trend"] == "stable"

    def test_trend_declining_detected(self, engineer):
        dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
        df = pd.DataFrame({
            "date": dates,
            "hrv_rmssd": [70 - i * 1.2 for i in range(30)],  # sharp decline
        })
        result = engineer._hrv_features(df)
        assert result["hrv_trend"] == "declining"

    def test_empty_df_returns_defaults(self, engineer):
        result = engineer._hrv_features(pd.DataFrame())
        assert result["hrv_baseline_30d"] == 50.0
        assert result["hrv_trend"] == "stable"


# ─────────────────────────────────────────────
# PROFILE FEATURES
# ─────────────────────────────────────────────

class TestProfileFeatures:

    def test_age_computed_from_dob(self, engineer):
        profile = {"date_of_birth": "1990-01-01", "sex": "female",
                   "height_cm": 165, "weight_kg": 62, "primary_goal": "sleep_quality",
                   "chronotype": "evening"}
        result = engineer._profile_features(profile)
        assert 30 <= result["age"] <= 40

    def test_bmi_computed(self, engineer):
        profile = {"date_of_birth": "1990-01-01", "sex": "male",
                   "height_cm": 180.0, "weight_kg": 80.0,
                   "primary_goal": "fitness", "chronotype": "morning"}
        result = engineer._profile_features(profile)
        # BMI = 80 / (1.8)^2 = 24.69
        assert abs(result["bmi"] - 24.7) < 0.2

    def test_missing_dob_uses_default_age(self, engineer):
        profile = {"sex": "male", "height_cm": 175, "weight_kg": 75,
                   "primary_goal": "fitness", "chronotype": "morning"}
        result = engineer._profile_features(profile)
        assert result["age"] == 35  # default


# ─────────────────────────────────────────────
# DERIVED FEATURES
# ─────────────────────────────────────────────

class TestDerivedFeatures:

    def test_recovery_composite_in_range(self, engineer):
        features = {
            "readiness_ema": 75.0,
            "hrv_pct_change": 0.05,
        }
        result = engineer._derived_features(features)
        assert 0 <= result["recovery_composite"] <= 130  # can exceed 100 slightly

    def test_high_stress_flag_true_when_stress_high(self, engineer):
        features = {"avg_stress_7d": 75.0, "readiness_ema": 65.0, "hrv_pct_change": 0.0}
        result = engineer._derived_features(features)
        assert result["high_stress_flag"] is True

    def test_high_stress_flag_false_when_stress_low(self, engineer):
        features = {"avg_stress_7d": 30.0, "readiness_ema": 80.0, "hrv_pct_change": 0.05}
        result = engineer._derived_features(features)
        assert result["high_stress_flag"] is False

    def test_activity_normalized_between_0_and_1(self, engineer):
        for steps in [0, 5000, 10000, 20000]:
            features = {"avg_steps_7d": float(steps), "readiness_ema": 75.0, "hrv_pct_change": 0.0}
            result = engineer._derived_features(features)
            assert 0.0 <= result["activity_level_normalized"] <= 1.0
