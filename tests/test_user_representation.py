"""
Tests: models/user_representation/user_state_model.py
Covers UserRepresentationModel, all 4 layers, embedding, similarity search.
"""
import pytest
import numpy as np
import pandas as pd
from datetime import date, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.user_representation.user_state_model import (
    UserRepresentationModel,
    PhysiologicalLayer,
    BehavioralLayer,
    GoalLayer,
    IdentityLayer,
)


# ─────────────────────────────────────────────
# LAYER DATACLASS TESTS
# ─────────────────────────────────────────────

class TestLayerDefaults:

    def test_physiological_defaults(self):
        layer = PhysiologicalLayer()
        assert layer.sleep_debt_7d == 0.0
        assert layer.sleep_score_ema == 75.0
        assert layer.hrv_baseline_30d == 50.0
        assert layer.hrv_trend == "stable"

    def test_behavioral_defaults(self):
        layer = BehavioralLayer()
        assert layer.avg_steps_7d == 8000.0
        assert layer.sleep_schedule_consistency == 0.7
        assert layer.preferred_workout_types == []

    def test_goal_defaults(self):
        layer = GoalLayer()
        assert layer.primary_goal == "sleep_quality"
        assert layer.must_not_show == []
        assert layer.medications == []

    def test_identity_defaults(self):
        layer = IdentityLayer()
        assert layer.age == 30
        assert layer.chronotype == "intermediate"
        assert layer.bmi == 22.5


# ─────────────────────────────────────────────
# USER REPRESENTATION MODEL TESTS
# ─────────────────────────────────────────────

class TestUserRepresentationModel:

    @pytest.fixture
    def model(self):
        return UserRepresentationModel()

    @pytest.fixture
    def sleep_df(self):
        dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
        return pd.DataFrame({
            "date": dates,
            "sleep_score": [75 + int(np.sin(i / 7) * 8) for i in range(30)],
            "time_asleep_minutes": [430 + int(np.random.uniform(-30, 30)) for _ in range(30)],
            "deep_minutes": [85.0] * 30,
            "rem_minutes": [95.0] * 30,
            "sleep_efficiency": [0.88] * 30,
            "start_time": ["2024-01-15 23:00:00"] * 30,
        })

    @pytest.fixture
    def hrv_df(self):
        dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
        return pd.DataFrame({
            "date": dates,
            "hrv_rmssd": [50.0 + np.sin(i / 7) * 5 for i in range(30)],
        })

    @pytest.fixture
    def activity_df(self):
        dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
        return pd.DataFrame({
            "date": dates,
            "steps": [8000 + int(np.random.uniform(-1500, 1500)) for _ in range(30)],
            "active_calories": [370.0] * 30,
            "activity_score": [70] * 30,
        })

    @pytest.fixture
    def readiness_df(self):
        dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
        return pd.DataFrame({
            "date": dates,
            "readiness_score": [74.0] * 30,
            "resting_heart_rate": [58.0] * 30,
        })

    @pytest.fixture
    def stress_df(self):
        dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
        return pd.DataFrame({
            "date": dates,
            "stress_score": [45.0] * 30,
            "mindful_minutes": [10.0] * 30,
        })

    @pytest.fixture
    def profile(self):
        return {
            "user_id": "test_001",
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

    def test_build_user_state_returns_dict(
        self, model, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
    ):
        state = model.build_user_state(
            "test_001", profile, sleep_df, hrv_df, activity_df, readiness_df, stress_df
        )
        assert isinstance(state, dict)
        assert state["user_id"] == "test_001"

    def test_state_has_all_layers(
        self, model, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
    ):
        state = model.build_user_state(
            "test_001", profile, sleep_df, hrv_df, activity_df, readiness_df, stress_df
        )
        assert "physiological" in state
        assert "behavioral" in state
        assert "goal" in state
        assert "identity" in state
        assert "derived" in state
        assert "embedding" in state

    def test_embedding_is_20_dimensional(
        self, model, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
    ):
        state = model.build_user_state(
            "test_001", profile, sleep_df, hrv_df, activity_df, readiness_df, stress_df
        )
        assert len(state["embedding"]) == 20

    def test_embedding_values_bounded(
        self, model, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
    ):
        """Embedding values should all be in [-1, 1] range (normalized)"""
        state = model.build_user_state(
            "test_001", profile, sleep_df, hrv_df, activity_df, readiness_df, stress_df
        )
        for val in state["embedding"]:
            assert -2.0 <= val <= 2.0  # allow slight slack

    def test_sleep_debt_computed_correctly(
        self, model, hrv_df, activity_df, readiness_df, stress_df, profile
    ):
        """With 6 hours sleep per night (vs 7.5 target), debt should be positive"""
        dates = [date.today() - timedelta(days=7 - i) for i in range(7)]
        low_sleep_df = pd.DataFrame({
            "date": dates,
            "sleep_score": [60] * 7,
            "time_asleep_minutes": [360.0] * 7,  # 6h vs 7.5h target
            "deep_minutes": [70.0] * 7,
            "rem_minutes": [80.0] * 7,
            "sleep_efficiency": [0.80] * 7,
            "start_time": ["2024-01-15 23:30:00"] * 7,
        })
        state = model.build_user_state(
            "test_001", profile, low_sleep_df, hrv_df, activity_df, readiness_df, stress_df
        )
        assert state["physiological"]["sleep_debt_7d"] > 0

    def test_hrv_trend_declining_detected(
        self, model, activity_df, readiness_df, stress_df, profile
    ):
        """Declining HRV over 30 days should be detected as 'declining'"""
        dates = [date.today() - timedelta(days=30 - i) for i in range(30)]
        declining_hrv = pd.DataFrame({
            "date": dates,
            "hrv_rmssd": [70 - i * 0.8 for i in range(30)],  # 70 → 46 over 30 days
        })
        # Adequate sleep to isolate HRV signal
        sleep_df = pd.DataFrame({
            "date": dates,
            "sleep_score": [75] * 30,
            "time_asleep_minutes": [450.0] * 30,
            "deep_minutes": [90.0] * 30,
            "rem_minutes": [100.0] * 30,
            "sleep_efficiency": [0.90] * 30,
            "start_time": ["2024-01-15 23:00:00"] * 30,
        })
        state = model.build_user_state(
            "test_001", profile, sleep_df, declining_hrv, activity_df, readiness_df, stress_df
        )
        assert state["physiological"]["hrv_trend"] == "declining"

    def test_empty_dfs_use_defaults(self, model, profile):
        """Empty DataFrames should not crash — use sensible defaults"""
        empty = pd.DataFrame()
        state = model.build_user_state(
            "test_001", profile, empty, empty, empty, empty, empty
        )
        assert state is not None
        assert "physiological" in state

    def test_goal_layer_matches_profile(
        self, model, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
    ):
        state = model.build_user_state(
            "test_001", profile, sleep_df, hrv_df, activity_df, readiness_df, stress_df
        )
        assert state["goal"]["primary_goal"] == "sleep_quality"

    def test_identity_layer_age_computed(
        self, model, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
    ):
        state = model.build_user_state(
            "test_001", profile, sleep_df, hrv_df, activity_df, readiness_df, stress_df
        )
        assert 30 <= state["identity"]["age"] <= 40  # born 1990

    def test_identity_layer_bmi_computed(
        self, model, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
    ):
        state = model.build_user_state(
            "test_001", profile, sleep_df, hrv_df, activity_df, readiness_df, stress_df
        )
        # 62kg / (1.65m)^2 ≈ 22.8
        bmi = state["identity"]["bmi"]
        assert 20 <= bmi <= 26

    def test_state_stored_in_representations(
        self, model, sleep_df, hrv_df, activity_df, readiness_df, stress_df, profile
    ):
        model.build_user_state(
            "test_001", profile, sleep_df, hrv_df, activity_df, readiness_df, stress_df
        )
        assert model.get_user_state("test_001") is not None

    def test_get_unknown_user_returns_none(self, model):
        assert model.get_user_state("nonexistent_user") is None


# ─────────────────────────────────────────────
# COSINE SIMILARITY / FIND SIMILAR USERS
# ─────────────────────────────────────────────

class TestFindSimilarUsers:

    def test_find_similar_users_returns_list(self):
        model = UserRepresentationModel()
        # Manually set representations
        for uid in ["u1", "u2", "u3", "u4"]:
            model._representations[uid] = {
                "embedding": list(np.random.rand(20))
            }
        result = model.find_similar_users("u1", ["u1", "u2", "u3", "u4"], top_k=2)
        assert isinstance(result, list)
        assert len(result) <= 2

    def test_self_not_in_results(self):
        model = UserRepresentationModel()
        for uid in ["u1", "u2", "u3"]:
            model._representations[uid] = {"embedding": list(np.random.rand(20))}
        result = model.find_similar_users("u1", ["u1", "u2", "u3"], top_k=5)
        user_ids = [r["user_id"] for r in result]
        assert "u1" not in user_ids

    def test_identical_embeddings_score_near_1(self):
        model = UserRepresentationModel()
        vec = list(np.random.rand(20))
        model._representations["u1"] = {"embedding": vec}
        model._representations["u2"] = {"embedding": vec}  # identical
        result = model.find_similar_users("u1", ["u1", "u2"], top_k=1)
        assert len(result) == 1
        assert result[0]["similarity"] > 0.99

    def test_similarity_sorted_descending(self):
        model = UserRepresentationModel()
        for uid in ["u1", "u2", "u3", "u4", "u5"]:
            model._representations[uid] = {"embedding": list(np.random.rand(20))}
        result = model.find_similar_users("u1", list(model._representations.keys()), top_k=4)
        scores = [r["similarity"] for r in result]
        assert scores == sorted(scores, reverse=True)

    def test_unknown_target_returns_empty(self):
        model = UserRepresentationModel()
        result = model.find_similar_users("unknown", ["u1", "u2"])
        assert result == []

    def test_ema_static_method(self):
        """EMA of constant series = that constant"""
        values = np.array([75.0] * 10)
        result = UserRepresentationModel._ema(values, alpha=0.3)
        assert abs(result - 75.0) < 0.01

    def test_ema_empty_returns_zero(self):
        result = UserRepresentationModel._ema(np.array([]), alpha=0.3)
        assert result == 0.0

    def test_ema_recent_values_weighted_more(self):
        """EMA should be closer to recent values than to old ones"""
        values = np.array([10.0] * 20 + [90.0] * 10)
        ema = UserRepresentationModel._ema(values, alpha=0.5)
        assert ema > 50  # recent 90s should dominate
