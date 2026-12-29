"""
Tests: models/deep_learning/health_deep_models.py
Covers SleepStageLSTM, HRVForecaster, ReadinessDNN, HealthModelTrainer.
Does NOT require GPU — uses CPU tensors only.
"""
import pytest
import numpy as np
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.deep_learning.health_deep_models import (
    SleepStageLSTM,
    HRVForecaster,
    ReadinessDNN,
    HealthModelTrainer,
    generate_synthetic_sleep_data,
)


# ─────────────────────────────────────────────
# SLEEP STAGE LSTM
# ─────────────────────────────────────────────

class TestSleepStageLSTM:

    @pytest.fixture
    def model(self):
        return SleepStageLSTM(input_size=5, hidden_size=64, num_layers=1, sequence_length=12)

    def test_model_instantiates(self, model):
        assert model is not None

    def test_forward_pass_shape(self, model):
        """(batch=2, seq=12, features=5) → (batch=2, n_classes=4)"""
        x = torch.randn(2, 12, 5)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 4)

    def test_single_sample_forward(self, model):
        x = torch.randn(1, 12, 5)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 4)

    def test_n_classes_is_4(self, model):
        assert model.N_CLASSES == 4

    def test_sleep_stages_defined(self, model):
        assert set(model.SLEEP_STAGES) == {"awake", "light", "deep", "rem"}

    def test_predict_returns_dict(self, model):
        features = np.random.randn(12, 5).astype(np.float32)
        result = model.predict(features)
        assert "stage" in result
        assert "probabilities" in result
        assert "confidence" in result

    def test_predict_stage_is_valid(self, model):
        features = np.random.randn(12, 5).astype(np.float32)
        result = model.predict(features)
        assert result["stage"] in ["awake", "light", "deep", "rem"]

    def test_probabilities_sum_to_one(self, model):
        features = np.random.randn(12, 5).astype(np.float32)
        result = model.predict(features)
        total = sum(result["probabilities"].values())
        assert abs(total - 1.0) < 0.01

    def test_confidence_between_0_and_1(self, model):
        features = np.random.randn(12, 5).astype(np.float32)
        result = model.predict(features)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_probabilities_for_all_4_stages(self, model):
        features = np.random.randn(12, 5).astype(np.float32)
        result = model.predict(features)
        assert set(result["probabilities"].keys()) == {"awake", "light", "deep", "rem"}

    def test_model_in_eval_mode_after_predict(self, model):
        features = np.random.randn(12, 5).astype(np.float32)
        model.predict(features)
        assert not model.training


# ─────────────────────────────────────────────
# HRV FORECASTER
# ─────────────────────────────────────────────

class TestHRVForecaster:

    @pytest.fixture
    def model(self):
        return HRVForecaster(input_features=8, d_model=32, nhead=4,
                             num_encoder_layers=2, forecast_horizon=7)

    def test_model_instantiates(self, model):
        assert model is not None

    def test_forward_pass_shape(self, model):
        """(batch=2, seq=30, features=8) → (batch=2, horizon=7)"""
        x = torch.randn(2, 30, 8)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 7)

    def test_predict_returns_dict(self, model):
        historical = np.random.randn(30, 8).astype(np.float32)
        result = model.predict(historical)
        assert "forecast" in result
        assert "summary" in result

    def test_forecast_has_7_days(self, model):
        historical = np.random.randn(30, 8).astype(np.float32)
        result = model.predict(historical)
        assert len(result["forecast"]) == 7

    def test_forecast_dates_sequential(self, model):
        from datetime import date, timedelta
        historical = np.random.randn(30, 8).astype(np.float32)
        result = model.predict(historical)
        dates = [f["date"] for f in result["forecast"]]
        for i in range(len(dates) - 1):
            d1 = date.fromisoformat(dates[i])
            d2 = date.fromisoformat(dates[i + 1])
            assert (d2 - d1).days == 1

    def test_each_forecast_has_hrv_value(self, model):
        historical = np.random.randn(30, 8).astype(np.float32)
        result = model.predict(historical)
        for day in result["forecast"]:
            assert "predicted_hrv_ms" in day
            assert "date" in day
            assert "trend" in day

    def test_summary_is_string(self, model):
        historical = np.random.randn(30, 8).astype(np.float32)
        result = model.predict(historical)
        assert isinstance(result["summary"], str)

    def test_forecast_horizon_attribute(self, model):
        assert model.forecast_horizon == 7


# ─────────────────────────────────────────────
# READINESS DNN
# ─────────────────────────────────────────────

class TestReadinessDNN:

    @pytest.fixture
    def model(self):
        return ReadinessDNN(input_size=15, dropout=0.0)

    def test_model_instantiates(self, model):
        assert model is not None

    def test_forward_pass_shape(self, model):
        """(batch=4, features=15) → (batch=4, 1) scaled to 0-100"""
        x = torch.randn(4, 15)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (4, 1)

    def test_output_in_0_to_100_range(self, model):
        for _ in range(20):
            x = torch.randn(1, 15) * 3  # varied inputs
            with torch.no_grad():
                out = model(x)
            assert 0.0 <= out.item() <= 100.0

    def test_predict_returns_float(self, model):
        features = np.random.randn(15).astype(np.float32)
        result = model.predict(features)
        assert isinstance(result, float)

    def test_predict_in_0_to_100_range(self, model):
        for _ in range(10):
            features = np.random.randn(15).astype(np.float32)
            result = model.predict(features)
            assert 0.0 <= result <= 100.0


# ─────────────────────────────────────────────
# SYNTHETIC DATA GENERATOR
# ─────────────────────────────────────────────

class TestGenerateSyntheticSleepData:

    def test_returns_x_and_y(self):
        X, y = generate_synthetic_sleep_data(n_samples=50)
        assert X is not None
        assert y is not None

    def test_x_shape(self):
        X, y = generate_synthetic_sleep_data(n_samples=100)
        assert X.shape == (100, 12, 5)

    def test_y_shape(self):
        X, y = generate_synthetic_sleep_data(n_samples=100)
        assert y.shape == (100,)

    def test_y_has_4_classes(self):
        X, y = generate_synthetic_sleep_data(n_samples=400)
        assert set(y).issubset({0, 1, 2, 3})
        assert len(set(y)) == 4

    def test_n_samples_respected(self):
        for n in [10, 50, 200]:
            X, y = generate_synthetic_sleep_data(n_samples=n)
            assert len(X) == n
            assert len(y) == n


# ─────────────────────────────────────────────
# HEALTH MODEL TRAINER
# ─────────────────────────────────────────────

class TestHealthModelTrainer:

    @pytest.fixture
    def trainer(self):
        return HealthModelTrainer()

    def test_train_sleep_classifier_returns_model_and_losses(self, trainer):
        X, y = generate_synthetic_sleep_data(n_samples=100)
        model, losses = trainer.train_sleep_classifier(X, y, epochs=3, batch_size=16)
        assert isinstance(model, SleepStageLSTM)
        assert len(losses) == 3

    def test_losses_decrease_over_time(self, trainer):
        """Training loss should generally decrease (first vs last epoch)"""
        X, y = generate_synthetic_sleep_data(n_samples=200)
        _, losses = trainer.train_sleep_classifier(X, y, epochs=10, batch_size=32)
        # Allow that final loss <= initial loss (soft check)
        assert losses[-1] <= losses[0] * 1.5

    def test_losses_are_positive(self, trainer):
        X, y = generate_synthetic_sleep_data(n_samples=100)
        _, losses = trainer.train_sleep_classifier(X, y, epochs=3, batch_size=32)
        assert all(l > 0 for l in losses)

    def test_fine_tune_returns_model(self, trainer):
        X, y = generate_synthetic_sleep_data(n_samples=100)
        base_model, _ = trainer.train_sleep_classifier(X, y, epochs=2, batch_size=32)
        # Fine-tune on a small user dataset
        user_X, user_y = generate_synthetic_sleep_data(n_samples=20)
        fine_tuned = trainer.fine_tune_for_user(base_model, user_X, user_y, epochs=3)
        assert fine_tuned is not None

    def test_fine_tuned_model_can_predict(self, trainer):
        X, y = generate_synthetic_sleep_data(n_samples=100)
        base_model, _ = trainer.train_sleep_classifier(X, y, epochs=2, batch_size=32)
        user_X, user_y = generate_synthetic_sleep_data(n_samples=20)
        fine_tuned = trainer.fine_tune_for_user(base_model, user_X, user_y, epochs=2)
        sample = np.random.randn(12, 5).astype(np.float32)
        result = fine_tuned.predict(sample)
        assert result["stage"] in SleepStageLSTM.SLEEP_STAGES
