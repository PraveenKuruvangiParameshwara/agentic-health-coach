"""
MyOura - Shared Test Fixtures
Reusable test data and helpers across all test modules.
"""
import pytest
import numpy as np
import pandas as pd
from datetime import date, datetime, timedelta
from typing import Dict, Any, List


# ─────────────────────────────────────────────
# DATE HELPERS
# ─────────────────────────────────────────────

def make_dates(n: int) -> List[date]:
    return [date.today() - timedelta(days=n - i) for i in range(n)]


# ─────────────────────────────────────────────
# SLEEP DATA FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture
def sample_sleep_df():
    """30 days of realistic sleep data"""
    dates = make_dates(30)
    return pd.DataFrame({
        "date": dates,
        "sleep_score": [75 + int(np.sin(i / 7) * 8) for i in range(30)],
        "time_asleep_minutes": [420 + int(np.sin(i / 5) * 30) for i in range(30)],
        "deep_minutes": [85 + int(np.random.uniform(-10, 10)) for _ in range(30)],
        "rem_minutes": [95 + int(np.random.uniform(-10, 10)) for _ in range(30)],
        "sleep_efficiency": [0.88 + np.random.uniform(-0.05, 0.05) for _ in range(30)],
        "start_time": [f"2024-01-{i+1:02d} 23:00:00" for i in range(30)],
    })


@pytest.fixture
def poor_sleep_df():
    """7 days of poor sleep — low score, high debt"""
    dates = make_dates(7)
    return pd.DataFrame({
        "date": dates,
        "sleep_score": [52, 55, 49, 58, 51, 53, 56],
        "time_asleep_minutes": [330, 345, 310, 360, 320, 340, 350],
        "deep_minutes": [40, 38, 35, 42, 36, 39, 41],
        "rem_minutes": [60, 65, 55, 70, 58, 63, 67],
        "sleep_efficiency": [0.75, 0.78, 0.72, 0.80, 0.73, 0.76, 0.79],
        "start_time": [f"2024-01-{i+1:02d} 01:00:00" for i in range(7)],  # very late
    })


@pytest.fixture
def great_sleep_df():
    """7 days of excellent sleep"""
    dates = make_dates(7)
    return pd.DataFrame({
        "date": dates,
        "sleep_score": [88, 91, 85, 92, 87, 90, 89],
        "time_asleep_minutes": [470, 480, 460, 490, 465, 475, 472],
        "deep_minutes": [105, 110, 98, 115, 102, 108, 106],
        "rem_minutes": [115, 120, 108, 122, 110, 118, 112],
        "sleep_efficiency": [0.93, 0.95, 0.91, 0.96, 0.92, 0.94, 0.93],
        "start_time": [f"2024-01-{i+1:02d} 22:30:00" for i in range(7)],
    })


# ─────────────────────────────────────────────
# HRV FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture
def sample_hrv_df():
    """30 days of HRV data with a realistic trend"""
    dates = make_dates(30)
    base = 50.0
    values = [base + np.sin(i / 7) * 8 + np.random.uniform(-2, 2) for i in range(30)]
    return pd.DataFrame({
        "date": dates,
        "hrv_rmssd": [round(v, 1) for v in values],
    })


@pytest.fixture
def declining_hrv_df():
    """7 days of clearly declining HRV (overtraining signal)"""
    dates = make_dates(7)
    return pd.DataFrame({
        "date": dates,
        "hrv_rmssd": [52, 48, 44, 40, 37, 34, 31],
    })


@pytest.fixture
def improving_hrv_df():
    """7 days of improving HRV (recovery)"""
    dates = make_dates(7)
    return pd.DataFrame({
        "date": dates,
        "hrv_rmssd": [30, 34, 38, 42, 46, 50, 54],
    })


# ─────────────────────────────────────────────
# ACTIVITY FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture
def sample_activity_df():
    dates = make_dates(30)
    return pd.DataFrame({
        "date": dates,
        "steps": [8000 + int(np.random.uniform(-2000, 2000)) for _ in range(30)],
        "active_calories": [380 + int(np.random.uniform(-80, 80)) for _ in range(30)],
        "activity_score": [70 + int(np.random.uniform(-10, 10)) for _ in range(30)],
    })


@pytest.fixture
def sedentary_activity_df():
    dates = make_dates(7)
    return pd.DataFrame({
        "date": dates,
        "steps": [1200, 900, 1500, 800, 1100, 950, 1300],
        "active_calories": [80, 60, 100, 50, 75, 65, 90],
        "activity_score": [25, 20, 30, 18, 22, 21, 28],
    })


# ─────────────────────────────────────────────
# READINESS FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture
def sample_readiness_df():
    dates = make_dates(30)
    return pd.DataFrame({
        "date": dates,
        "readiness_score": [75 + int(np.random.uniform(-10, 10)) for _ in range(30)],
        "resting_heart_rate": [58 + int(np.random.uniform(-4, 4)) for _ in range(30)],
    })


# ─────────────────────────────────────────────
# STRESS FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture
def sample_stress_df():
    dates = make_dates(30)
    return pd.DataFrame({
        "date": dates,
        "stress_score": [45 + int(np.random.uniform(-15, 15)) for _ in range(30)],
        "mindful_minutes": [10 + int(np.random.uniform(-5, 20)) for _ in range(30)],
    })


# ─────────────────────────────────────────────
# USER PROFILE FIXTURES
# ─────────────────────────────────────────────

@pytest.fixture
def sample_profile():
    return {
        "user_id": "test_user_001",
        "date_of_birth": "1990-03-15",
        "sex": "female",
        "height_cm": 165.0,
        "weight_kg": 62.0,
        "primary_goal": "sleep_quality",
        "secondary_goals": ["stress_reduction"],
        "chronotype": "evening",
        "health_conditions": [],
        "medications": [],
    }


@pytest.fixture
def fitness_profile():
    return {
        "user_id": "test_user_002",
        "date_of_birth": "1985-07-22",
        "sex": "male",
        "height_cm": 180.0,
        "weight_kg": 82.0,
        "primary_goal": "fitness",
        "secondary_goals": ["longevity"],
        "chronotype": "morning",
        "health_conditions": [],
        "medications": [],
    }


# ─────────────────────────────────────────────
# USER STATE FIXTURE
# ─────────────────────────────────────────────

@pytest.fixture
def sample_user_state():
    return {
        "user_id": "test_user_001",
        "physiological": {
            "sleep_score_ema": 76.0,
            "sleep_debt_7d": 2.1,
            "hrv_baseline_30d": 48.0,
            "hrv_trend": "declining",
            "hrv_pct_change_7d": -12.5,
            "readiness_ema": 74.0,
            "resting_hr_baseline": 58.0,
            "temperature_trend": 0.1,
        },
        "behavioral": {
            "avg_steps_7d": 8432.0,
            "avg_active_cal_7d": 387.0,
            "workout_frequency_7d": 3,
            "avg_mindful_minutes_7d": 5.0,
            "sleep_schedule_consistency": 0.72,
            "intervention_response_rate": 0.5,
        },
        "goal": {
            "primary_goal": "sleep_quality",
            "secondary_goals": ["stress_reduction"],
            "health_conditions": [],
        },
        "identity": {
            "age": 34,
            "sex": "female",
            "chronotype": "evening",
            "bmi": 22.8,
        },
        "derived": {
            "recovery_composite": 71.0,
            "sleep_quality_composite": 68.0,
            "activity_level_normalized": 0.84,
            "high_stress_flag": False,
        },
    }


@pytest.fixture
def low_readiness_user_state():
    """User state with very low readiness — should route to recovery interventions"""
    return {
        "user_id": "test_user_low",
        "physiological": {
            "sleep_score_ema": 52.0,
            "sleep_debt_7d": 6.5,
            "hrv_baseline_30d": 38.0,
            "hrv_trend": "declining",
            "hrv_pct_change_7d": -25.0,
            "readiness_ema": 42.0,
        },
        "behavioral": {"avg_steps_7d": 3000.0, "avg_mindful_minutes_7d": 0.0},
        "goal": {"primary_goal": "sleep_quality", "secondary_goals": []},
        "identity": {"age": 40, "sex": "male", "chronotype": "morning", "bmi": 26.0},
        "derived": {"recovery_composite": 35.0, "high_stress_flag": True},
    }
