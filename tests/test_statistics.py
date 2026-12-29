"""
Tests: pipelines/evaluation/statistics.py
Covers rolling stats, sleep debt, anomaly detection, correlations,
experiment analysis, PSM, uplift modeling.
"""
import pytest
import numpy as np
import pandas as pd
from datetime import date, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pipelines.evaluation.statistics import (
    compute_rolling_stats,
    compute_sleep_debt,
    detect_anomaly_zscore,
    compute_health_correlations,
    analyze_health_experiment,
    compute_sample_size,
    propensity_score_matching,
    compute_uplift_by_segment,
)


# ─────────────────────────────────────────────
# ROLLING STATISTICS
# ─────────────────────────────────────────────

class TestComputeRollingStats:

    @pytest.fixture
    def series(self):
        return pd.Series([70, 72, 68, 75, 71, 73, 69, 76, 74, 70,
                          72, 71, 73, 68, 75, 70, 72, 74, 71, 73,
                          69, 75, 72, 70, 71, 73, 74, 72, 70, 71])

    def test_returns_dataframe(self, series):
        result = compute_rolling_stats(series, window=7)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, series):
        result = compute_rolling_stats(series, window=7)
        assert "raw" in result.columns
        assert "rolling_mean_7d" in result.columns
        assert "rolling_std_7d" in result.columns
        assert "ema_7d" in result.columns
        assert "z_score" in result.columns
        assert "pct_from_30d_baseline" in result.columns

    def test_rolling_mean_length_matches(self, series):
        result = compute_rolling_stats(series, window=7)
        assert len(result) == len(series)

    def test_rolling_mean_values_correct(self):
        """First 7-window mean should be average of first 7 values"""
        s = pd.Series([10.0] * 30)
        result = compute_rolling_stats(s, window=7)
        # For a constant series, rolling mean equals that constant
        assert abs(result["rolling_mean_7d"].dropna().iloc[0] - 10.0) < 0.01

    def test_constant_series_std_zero(self):
        s = pd.Series([75.0] * 30)
        result = compute_rolling_stats(s, window=7)
        assert result["rolling_std_7d"].dropna().max() < 1e-8

    def test_custom_window_used(self, series):
        result = compute_rolling_stats(series, window=14)
        assert "rolling_mean_14d" in result.columns


# ─────────────────────────────────────────────
# SLEEP DEBT
# ─────────────────────────────────────────────

class TestComputeSleepDebt:

    def test_no_debt_when_sleeping_enough(self):
        hours = pd.Series([7.5] * 10)  # exactly at target
        debt = compute_sleep_debt(hours, target_hours=7.5)
        assert debt.iloc[-1] == 0.0

    def test_debt_accumulates_with_short_sleep(self):
        hours = pd.Series([6.0] * 7)  # 1.5h short each night
        debt = compute_sleep_debt(hours, target_hours=7.5)
        assert debt.iloc[-1] > 0

    def test_debt_never_negative(self):
        hours = pd.Series([9.0] * 10)  # oversleeping
        debt = compute_sleep_debt(hours, target_hours=7.5)
        assert (debt >= 0).all()

    def test_debt_recovers_with_long_sleep(self):
        """High sleep debt followed by long sleep should reduce debt"""
        short = [5.0] * 5   # build up debt
        long = [9.5] * 5    # recover
        hours = pd.Series(short + long)
        debt = compute_sleep_debt(hours)
        # Debt should be higher in the middle than at the end
        mid_debt = debt.iloc[4]
        end_debt = debt.iloc[-1]
        assert end_debt < mid_debt

    def test_custom_target(self):
        hours = pd.Series([8.0] * 7)
        debt_low_target = compute_sleep_debt(hours, target_hours=7.0)
        debt_high_target = compute_sleep_debt(hours, target_hours=9.0)
        assert debt_high_target.iloc[-1] > debt_low_target.iloc[-1]

    def test_output_length_matches_input(self):
        hours = pd.Series([7.5] * 20)
        debt = compute_sleep_debt(hours)
        assert len(debt) == 20

    def test_exponential_decay_applied(self):
        """Debt should decay even without recovery sleep"""
        hours = pd.Series([5.0] * 3 + [7.5] * 10)
        debt = compute_sleep_debt(hours)
        # After 10 nights of adequate sleep, debt should approach 0
        assert debt.iloc[-1] < 0.5


# ─────────────────────────────────────────────
# ANOMALY DETECTION
# ─────────────────────────────────────────────

class TestDetectAnomalyZscore:

    @pytest.fixture
    def stable_series(self):
        """30 stable values + 1 extreme outlier"""
        np.random.seed(42)
        base = [75.0 + np.random.uniform(-2, 2) for _ in range(30)]
        return pd.Series(base)

    def test_returns_boolean_series(self, stable_series):
        result = detect_anomaly_zscore(stable_series)
        assert result.dtype == bool

    def test_stable_values_not_flagged(self, stable_series):
        result = detect_anomaly_zscore(stable_series)
        # With small random variation, most should not be anomalies
        flagged = result.dropna().sum()
        assert flagged <= 3  # allow up to 3 false positives

    def test_extreme_outlier_flagged(self):
        normal = [75.0] * 30
        # Add extreme outlier at end (far outside z=2.5)
        data = pd.Series(normal + [150.0])
        result = detect_anomaly_zscore(data, threshold=2.5)
        # The last value should be flagged
        assert result.iloc[-1] is True or result.iloc[-1] == True

    def test_custom_threshold(self):
        normal = [75.0] * 30
        data = pd.Series(normal + [100.0])
        strict = detect_anomaly_zscore(data, threshold=1.0)
        loose = detect_anomaly_zscore(data, threshold=4.0)
        # Strict threshold flags more
        assert strict.sum() >= loose.sum()


# ─────────────────────────────────────────────
# CORRELATION ANALYSIS
# ─────────────────────────────────────────────

class TestComputeHealthCorrelations:

    @pytest.fixture
    def health_df(self):
        np.random.seed(42)
        n = 60
        steps = np.random.normal(8000, 1500, n)
        # Sleep positively correlated with steps (lagged)
        sleep = 70 + steps / 200 + np.random.normal(0, 3, n)
        return pd.DataFrame({
            "sleep_score": sleep,
            "steps": steps,
            "hrv_rmssd": np.random.normal(50, 8, n),
            "stress_score": np.random.normal(45, 12, n),
        })

    def test_returns_dict(self, health_df):
        result = compute_health_correlations(health_df)
        assert isinstance(result, dict)

    def test_has_correlation_and_pvalue(self, health_df):
        result = compute_health_correlations(health_df)
        for key, val in result.items():
            assert "correlation" in val
            assert "p_value" in val
            assert "significant" in val

    def test_correlation_in_range(self, health_df):
        result = compute_health_correlations(health_df)
        for key, val in result.items():
            assert -1.0 <= val["correlation"] <= 1.0

    def test_missing_sleep_score_returns_empty(self):
        df = pd.DataFrame({"hrv_rmssd": [50, 48, 52], "steps": [8000, 7500, 9000]})
        result = compute_health_correlations(df)
        assert result == {}

    def test_insufficient_data_skipped(self):
        """Columns with < 10 valid pairs after lag should be skipped"""
        df = pd.DataFrame({
            "sleep_score": [75.0] * 5,
            "steps": [8000.0] * 5,
        })
        result = compute_health_correlations(df)
        assert result == {}


# ─────────────────────────────────────────────
# EXPERIMENT ANALYSIS
# ─────────────────────────────────────────────

class TestAnalyzeHealthExperiment:

    @pytest.fixture
    def significant_results(self):
        np.random.seed(42)
        control = list(np.random.normal(70, 8, 100))
        treatment = list(np.random.normal(77, 8, 100))  # clear lift
        return control, treatment

    @pytest.fixture
    def null_results(self):
        np.random.seed(42)
        control = list(np.random.normal(70, 8, 100))
        treatment = list(np.random.normal(70.3, 8, 100))  # tiny/no effect
        return control, treatment

    def test_returns_experiment_result_object(self, significant_results):
        ctrl, trt = significant_results
        result = analyze_health_experiment(ctrl, trt)
        assert hasattr(result, "treatment_name")
        assert hasattr(result, "effect_size")
        assert hasattr(result, "p_value")
        assert hasattr(result, "is_significant")

    def test_significant_positive_effect_detected(self, significant_results):
        ctrl, trt = significant_results
        result = analyze_health_experiment(ctrl, trt)
        assert result.is_significant is True
        assert result.effect_size > 0

    def test_null_effect_not_significant(self, null_results):
        ctrl, trt = null_results
        result = analyze_health_experiment(ctrl, trt)
        assert result.is_significant is False

    def test_cohen_d_reasonable(self, significant_results):
        ctrl, trt = significant_results
        result = analyze_health_experiment(ctrl, trt)
        # 7-point lift with std=8 → d ≈ 0.875 (large effect)
        assert result.effect_size > 0.5

    def test_ci_contains_true_effect(self, significant_results):
        ctrl, trt = significant_results
        result = analyze_health_experiment(ctrl, trt)
        # True effect ≈ 7. CI should contain it.
        assert result.confidence_interval[0] < 8
        assert result.confidence_interval[1] > 4

    def test_recommendation_is_string(self, significant_results):
        ctrl, trt = significant_results
        result = analyze_health_experiment(ctrl, trt)
        assert isinstance(result.recommendation, str)

    def test_custom_treatment_name(self, significant_results):
        ctrl, trt = significant_results
        result = analyze_health_experiment(ctrl, trt, treatment_name="consistent_bedtime")
        assert result.treatment_name == "consistent_bedtime"


# ─────────────────────────────────────────────
# SAMPLE SIZE CALCULATION
# ─────────────────────────────────────────────

class TestComputeSampleSize:

    def test_reasonable_sample_for_medium_effect(self):
        n = compute_sample_size(effect_size=0.5, alpha=0.05, power=0.80)
        assert 50 < n < 150  # medium effect, typical result ~64

    def test_large_effect_needs_fewer_samples(self):
        n_small_effect = compute_sample_size(effect_size=0.2)
        n_large_effect = compute_sample_size(effect_size=0.8)
        assert n_large_effect < n_small_effect

    def test_higher_power_needs_more_samples(self):
        n_80 = compute_sample_size(effect_size=0.5, power=0.80)
        n_95 = compute_sample_size(effect_size=0.5, power=0.95)
        assert n_95 > n_80

    def test_smaller_alpha_needs_more_samples(self):
        n_05 = compute_sample_size(effect_size=0.5, alpha=0.05)
        n_01 = compute_sample_size(effect_size=0.5, alpha=0.01)
        assert n_01 > n_05

    def test_returns_integer(self):
        n = compute_sample_size()
        assert isinstance(n, int)

    def test_minimum_positive(self):
        n = compute_sample_size(effect_size=2.0)  # very large effect
        assert n >= 2


# ─────────────────────────────────────────────
# PROPENSITY SCORE MATCHING
# ─────────────────────────────────────────────

class TestPropensityScoreMatching:

    @pytest.fixture
    def observational_data(self):
        np.random.seed(42)
        n = 200
        engagement = np.random.randint(0, 2, n)  # confounder
        # treatment correlated with engagement (confound)
        treatment = (engagement * 0.6 + np.random.uniform(0, 0.4, n) > 0.5).astype(int)
        # outcome affected by both treatment and engagement
        outcome = 70 + treatment * 5 + engagement * 3 + np.random.normal(0, 5, n)
        return pd.DataFrame({
            "treatment": treatment,
            "outcome": outcome,
            "engagement_level": engagement,
            "age": np.random.randint(20, 60, n),
        })

    def test_returns_dict(self, observational_data):
        result = propensity_score_matching(
            observational_data, "treatment", "outcome", ["engagement_level", "age"]
        )
        assert isinstance(result, dict)

    def test_has_required_keys(self, observational_data):
        result = propensity_score_matching(
            observational_data, "treatment", "outcome", ["engagement_level", "age"]
        )
        assert "ate" in result
        assert "p_value" in result
        assert "is_significant" in result
        assert "interpretation" in result
        assert "n_matched_pairs" in result

    def test_ate_is_numeric(self, observational_data):
        result = propensity_score_matching(
            observational_data, "treatment", "outcome", ["engagement_level", "age"]
        )
        assert isinstance(result["ate"], float)

    def test_matched_pairs_positive(self, observational_data):
        result = propensity_score_matching(
            observational_data, "treatment", "outcome", ["engagement_level"]
        )
        assert result["n_matched_pairs"] > 0


# ─────────────────────────────────────────────
# UPLIFT MODELING
# ─────────────────────────────────────────────

class TestComputeUpliftBySegment:

    @pytest.fixture
    def segmented_data(self):
        np.random.seed(42)
        n = 300
        segment = np.random.choice(["morning_type", "evening_type", "intermediate"], n)
        treatment = np.random.randint(0, 2, n)
        # morning_type responds better to treatment
        outcome = np.where(
            segment == "morning_type",
            70 + treatment * 8 + np.random.normal(0, 4, n),
            70 + treatment * 2 + np.random.normal(0, 4, n),
        )
        return pd.DataFrame({
            "segment": segment,
            "treatment": treatment,
            "sleep_score": outcome,
        })

    def test_returns_dataframe(self, segmented_data):
        result = compute_uplift_by_segment(
            segmented_data, "segment", "treatment", "sleep_score"
        )
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, segmented_data):
        result = compute_uplift_by_segment(
            segmented_data, "segment", "treatment", "sleep_score"
        )
        assert "segment" in result.columns
        assert "uplift" in result.columns
        assert "p_value" in result.columns

    def test_sorted_by_uplift_descending(self, segmented_data):
        result = compute_uplift_by_segment(
            segmented_data, "segment", "treatment", "sleep_score"
        )
        uplift_vals = result["uplift"].tolist()
        assert uplift_vals == sorted(uplift_vals, reverse=True)

    def test_morning_type_has_highest_uplift(self, segmented_data):
        """morning_type gets +8 from treatment, others get +2 — should rank first"""
        result = compute_uplift_by_segment(
            segmented_data, "segment", "treatment", "sleep_score"
        )
        top_segment = result.iloc[0]["segment"]
        assert top_segment == "morning_type"
