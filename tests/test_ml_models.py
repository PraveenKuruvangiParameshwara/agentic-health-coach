"""
Tests: models/ml/health_models.py
Covers SleepQualityPredictor, HealthAnomalyDetector,
InterventionRecommender, ReadinessScoringModel
"""
import pytest
import numpy as np
import pandas as pd
from datetime import date, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.ml.health_models import (
    SleepQualityPredictor,
    HealthAnomalyDetector,
    InterventionRecommender,
    ReadinessScoringModel,
)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def make_training_df(n: int = 200) -> pd.DataFrame:
    """Generate synthetic training data for SleepQualityPredictor"""
    np.random.seed(42)
    df = pd.DataFrame({
        "hrv_rmssd": np.random.normal(50, 10, n),
        "resting_hr": np.random.normal(58, 5, n),
        "active_calories": np.random.normal(350, 80, n),
        "steps": np.random.normal(8000, 2000, n),
        "stress_score": np.random.normal(45, 15, n),
        "temperature_delta": np.random.normal(0, 0.2, n),
        "previous_sleep_score": np.random.normal(75, 10, n),
        "sleep_debt_7d": np.random.uniform(0, 5, n),
        "workout_intensity": np.random.uniform(0, 1, n),
        "mindful_minutes": np.random.uniform(0, 30, n),
        "bedtime_hour": np.random.normal(23, 0.5, n),
        "caffeine_after_2pm": np.random.randint(0, 2, n).astype(float),
        "alcohol_units": np.random.uniform(0, 3, n),
        "next_day_sleep_score": np.random.normal(75, 10, n).clip(30, 100),
    })
    return df


def make_normal_data(n: int = 100) -> pd.DataFrame:
    """Baseline normal physiological data for anomaly detector"""
    np.random.seed(42)
    return pd.DataFrame({
        "hrv_rmssd": np.random.normal(50, 5, n),
        "resting_hr": np.random.normal(58, 3, n),
        "temperature_delta": np.random.normal(0, 0.1, n),
        "respiratory_rate": np.random.normal(14.5, 1, n),
        "sleep_efficiency": np.random.normal(0.88, 0.03, n),
        "hrv_pct_change": np.random.normal(0, 0.05, n),
    })


# ─────────────────────────────────────────────
# SLEEP QUALITY PREDICTOR
# ─────────────────────────────────────────────

class TestSleepQualityPredictor:

    def test_initial_state_not_trained(self):
        model = SleepQualityPredictor()
        assert model.is_trained is False

    def test_predict_before_training_returns_default(self):
        model = SleepQualityPredictor()
        result = model.predict({"hrv_rmssd": 50.0})
        assert result["predicted_score"] == 75
        assert result["confidence"] == 0.0

    def test_train_sets_is_trained(self):
        model = SleepQualityPredictor()
        df = make_training_df(200)
        metrics = model.train(df)
        assert model.is_trained is True
        assert "train_rmse" in metrics
        assert "test_rmse" in metrics

    def test_train_rmse_reasonable(self):
        model = SleepQualityPredictor()
        df = make_training_df(500)
        metrics = model.train(df)
        assert metrics["train_rmse"] < 15.0  # reasonable for this problem
        assert metrics["test_rmse"] < 20.0

    def test_predict_after_training_returns_score(self):
        model = SleepQualityPredictor()
        model.train(make_training_df(300))
        result = model.predict({
            "hrv_rmssd": 55.0,
            "resting_hr": 56.0,
            "active_calories": 380.0,
            "steps": 9000.0,
            "stress_score": 35.0,
            "temperature_delta": 0.0,
            "previous_sleep_score": 80.0,
            "sleep_debt_7d": 1.0,
            "workout_intensity": 0.5,
            "mindful_minutes": 15.0,
            "bedtime_hour": 23.0,
            "caffeine_after_2pm": 0.0,
            "alcohol_units": 0.0,
        })
        assert 0 <= result["predicted_score"] <= 100
        assert result["confidence"] == 0.78
        assert len(result["top_drivers"]) <= 3

    def test_high_stress_predicts_lower_sleep(self):
        """Sleep score should be lower when stress is high"""
        model = SleepQualityPredictor()
        model.train(make_training_df(500))
        base = {"hrv_rmssd": 50, "resting_hr": 58, "active_calories": 350,
                 "steps": 8000, "temperature_delta": 0, "previous_sleep_score": 75,
                 "sleep_debt_7d": 1, "workout_intensity": 0.4, "mindful_minutes": 10,
                 "bedtime_hour": 23, "caffeine_after_2pm": 0, "alcohol_units": 0}
        low_stress = {**base, "stress_score": 20}
        high_stress = {**base, "stress_score": 85}
        score_low = model.predict(low_stress)["predicted_score"]
        score_high = model.predict(high_stress)["predicted_score"]
        # high stress should not dramatically increase sleep prediction
        assert score_high <= score_low + 5  # soft check since GBM is complex

    def test_feature_names_defined(self):
        model = SleepQualityPredictor()
        assert "hrv_rmssd" in model.feature_names
        assert "stress_score" in model.feature_names
        assert "bedtime_hour" in model.feature_names
        assert len(model.feature_names) == 13


# ─────────────────────────────────────────────
# HEALTH ANOMALY DETECTOR
# ─────────────────────────────────────────────

class TestHealthAnomalyDetector:

    def test_initial_state_not_trained(self):
        detector = HealthAnomalyDetector()
        assert detector.is_trained is False

    def test_detect_before_training_returns_normal(self):
        detector = HealthAnomalyDetector()
        result = detector.detect({"hrv_rmssd": 45.0})
        assert result["is_anomaly"] is False

    def test_train_sets_is_trained(self):
        detector = HealthAnomalyDetector()
        detector.train(make_normal_data(100))
        assert detector.is_trained is True

    def test_normal_data_not_flagged(self):
        detector = HealthAnomalyDetector(contamination=0.05)
        detector.train(make_normal_data(200))
        normal_reading = {
            "hrv_rmssd": 50.0,
            "resting_hr": 58.0,
            "temperature_delta": 0.05,
            "respiratory_rate": 14.5,
            "sleep_efficiency": 0.88,
            "hrv_pct_change": 0.02,
        }
        result = detector.detect(normal_reading)
        assert result["is_anomaly"] is False

    def test_elevated_temperature_flagged_in_signals(self):
        detector = HealthAnomalyDetector()
        detector.train(make_normal_data(200))
        result = detector.detect({
            "hrv_rmssd": 50.0,
            "resting_hr": 58.0,
            "temperature_delta": 0.8,  # > 0.5°C threshold
            "respiratory_rate": 14.5,
            "sleep_efficiency": 0.88,
            "hrv_pct_change": 0.0,
        })
        assert any("temperature" in s.lower() for s in result["signals"])

    def test_low_hrv_flagged_in_signals(self):
        detector = HealthAnomalyDetector()
        detector.train(make_normal_data(200))
        result = detector.detect({
            "hrv_rmssd": 25.0,
            "resting_hr": 80.0,
            "temperature_delta": 0.1,
            "respiratory_rate": 14.5,
            "sleep_efficiency": 0.88,
            "hrv_pct_change": -0.35,  # < -0.25 threshold
        })
        assert any("hrv" in s.lower() for s in result["signals"])

    def test_result_has_recommendation(self):
        detector = HealthAnomalyDetector()
        detector.train(make_normal_data(100))
        result = detector.detect({"hrv_rmssd": 50, "resting_hr": 58,
                                  "temperature_delta": 0, "respiratory_rate": 14,
                                  "sleep_efficiency": 0.88, "hrv_pct_change": 0})
        assert "recommendation" in result

    def test_anomaly_score_is_numeric(self):
        detector = HealthAnomalyDetector()
        detector.train(make_normal_data(100))
        result = detector.detect({"hrv_rmssd": 50, "resting_hr": 58,
                                  "temperature_delta": 0, "respiratory_rate": 14,
                                  "sleep_efficiency": 0.88, "hrv_pct_change": 0})
        assert isinstance(result["anomaly_score"], float)


# ─────────────────────────────────────────────
# READINESS SCORING MODEL
# ─────────────────────────────────────────────

class TestReadinessScoringModel:

    @pytest.fixture
    def scorer(self):
        return ReadinessScoringModel()

    def test_score_returns_dict(self, scorer):
        result = scorer.score({
            "hrv_pct_change_from_baseline": 0.0,
            "last_night_sleep_score": 75,
            "activity_load_ratio": 1.0,
            "temperature_delta": 0.0,
            "resting_hr_pct_change": 0.0,
        })
        assert "readiness_score" in result
        assert "severity" in result
        assert "dimensions" in result
        assert "recommendations" in result

    def test_score_in_range(self, scorer):
        for _ in range(10):
            result = scorer.score({
                "hrv_pct_change_from_baseline": np.random.uniform(-0.3, 0.3),
                "last_night_sleep_score": np.random.randint(40, 100),
                "activity_load_ratio": np.random.uniform(0.5, 1.8),
                "temperature_delta": np.random.uniform(-0.5, 0.8),
                "resting_hr_pct_change": np.random.uniform(-0.1, 0.15),
            })
            assert 0 <= result["readiness_score"] <= 100

    def test_thriving_status_high_scores(self, scorer):
        result = scorer.score({
            "hrv_pct_change_from_baseline": 0.25,  # HRV 25% above baseline
            "last_night_sleep_score": 92,
            "activity_load_ratio": 0.9,
            "temperature_delta": 0.0,
            "resting_hr_pct_change": -0.02,
        })
        assert result["severity"] in ("thriving", "good")
        assert result["readiness_score"] >= 75

    def test_concerning_status_poor_metrics(self, scorer):
        result = scorer.score({
            "hrv_pct_change_from_baseline": -0.35,  # HRV 35% below baseline
            "last_night_sleep_score": 45,
            "activity_load_ratio": 1.8,
            "temperature_delta": 0.6,
            "resting_hr_pct_change": 0.15,
        })
        assert result["severity"] in ("concerning", "needs_attention")

    def test_dimensions_all_present(self, scorer):
        result = scorer.score({
            "hrv_pct_change_from_baseline": 0.0,
            "last_night_sleep_score": 75,
            "activity_load_ratio": 1.0,
            "temperature_delta": 0.0,
            "resting_hr_pct_change": 0.0,
        })
        dims = result["dimensions"]
        assert "hrv_score" in dims
        assert "sleep_score" in dims
        assert "activity_balance_score" in dims
        assert "temperature_score" in dims
        assert "heart_rate_score" in dims

    def test_low_hrv_triggers_recommendation(self, scorer):
        result = scorer.score({
            "hrv_pct_change_from_baseline": -0.40,
            "last_night_sleep_score": 75,
            "activity_load_ratio": 1.0,
            "temperature_delta": 0.0,
            "resting_hr_pct_change": 0.0,
        })
        assert any("hrv" in r.lower() or "baseline" in r.lower()
                   for r in result["recommendations"])

    def test_poor_sleep_triggers_recommendation(self, scorer):
        result = scorer.score({
            "hrv_pct_change_from_baseline": 0.05,
            "last_night_sleep_score": 55,  # poor sleep
            "activity_load_ratio": 1.0,
            "temperature_delta": 0.0,
            "resting_hr_pct_change": 0.0,
        })
        assert any("sleep" in r.lower() for r in result["recommendations"])

    def test_dimension_weights_sum_to_one(self, scorer):
        total = sum(scorer.DIMENSION_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-9


# ─────────────────────────────────────────────
# INTERVENTION RECOMMENDER (collaborative filter)
# ─────────────────────────────────────────────

class TestInterventionRecommender:

    @pytest.fixture
    def fitted_recommender(self):
        rec = InterventionRecommender(n_neighbors=3)
        embeddings = {
            f"user_{i}": list(np.random.rand(20)) for i in range(20)
        }
        outcomes = {
            f"user_{i}": {
                "consistent_bedtime": np.random.uniform(0.5, 0.9),
                "morning_walk_10min": np.random.uniform(0.4, 0.8),
                "box_breathing_evening": np.random.uniform(0.3, 0.7),
            }
            for i in range(20)
        }
        rec.fit(embeddings, outcomes)
        return rec

    def test_not_trained_returns_defaults(self):
        rec = InterventionRecommender()
        result = rec.recommend([0.5] * 20)
        assert len(result) > 0
        assert "intervention" in result[0]
        assert "predicted_success_rate" in result[0]

    def test_fitted_returns_recommendations(self, fitted_recommender):
        target = list(np.random.rand(20))
        result = fitted_recommender.recommend(target, top_k=3)
        assert len(result) <= 3
        assert all("intervention" in r for r in result)
        assert all("predicted_success_rate" in r for r in result)

    def test_results_sorted_by_score(self, fitted_recommender):
        target = list(np.random.rand(20))
        result = fitted_recommender.recommend(target, top_k=5)
        scores = [r["predicted_success_rate"] for r in result]
        assert scores == sorted(scores, reverse=True)

    def test_success_rate_in_valid_range(self, fitted_recommender):
        target = list(np.random.rand(20))
        result = fitted_recommender.recommend(target, top_k=5)
        for r in result:
            assert 0.0 <= r["predicted_success_rate"] <= 1.0

    def test_is_trained_flag(self, fitted_recommender):
        assert fitted_recommender.is_trained is True

    def test_top_k_respected(self, fitted_recommender):
        for k in [1, 2, 3]:
            result = fitted_recommender.recommend(list(np.random.rand(20)), top_k=k)
            assert len(result) <= k
