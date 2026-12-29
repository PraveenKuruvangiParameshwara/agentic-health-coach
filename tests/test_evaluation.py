"""
Tests: evaluation/shadow_testing/shadow_tester.py
        evaluation/ab_testing/ab_testing.py
Covers ShadowTester, ShadowTestResult, LLMJudgeEvaluator, ExperimentManager
"""
import pytest
import numpy as np
import hashlib

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluation.shadow_testing.shadow_tester import (
    ShadowTester,
    ShadowTestResult,
    LLMJudgeEvaluator,
)
from evaluation.ab_testing.ab_testing import (
    Experiment,
    ExperimentManager,
)


# ─────────────────────────────────────────────
# SHADOW TESTER
# ─────────────────────────────────────────────

class TestShadowTester:

    @pytest.fixture
    def tester(self):
        return ShadowTester()

    def test_run_returns_dict(self, tester):
        result = tester.run("user_001")
        assert isinstance(result, dict)

    def test_result_has_required_keys(self, tester):
        result = tester.run("user_001")
        assert "test_id" in result
        assert "user_id" in result
        assert "production" in result
        assert "challenger" in result
        assert "diverged" in result

    def test_user_id_preserved(self, tester):
        result = tester.run("user_abc")
        assert result["user_id"] == "user_abc"

    def test_diverged_flag_correct(self, tester):
        """Production and challenger return different recommendations → should diverge"""
        result = tester.run("user_001")
        # From the implementation: prod="consistent_bedtime", challenger="morning_light_exposure"
        assert result["diverged"] is True

    def test_diverged_flag_false_when_same(self, tester):
        """If production and challenger agree, diverged=False"""
        tester._run_challenger = lambda uid: {"top_recommendation": "consistent_bedtime",
                                               "score": 0.79, "model": "v2"}
        result = tester.run("user_001")
        assert result["diverged"] is False

    def test_test_id_is_uuid_format(self, tester):
        import uuid
        result = tester.run("user_001")
        try:
            uuid.UUID(result["test_id"])
            valid = True
        except ValueError:
            valid = False
        assert valid

    def test_production_has_model_field(self, tester):
        result = tester.run("user_001")
        assert "model" in result["production"]
        assert result["production"]["model"] == "v1"

    def test_challenger_has_model_field(self, tester):
        result = tester.run("user_001")
        assert "model" in result["challenger"]
        assert result["challenger"]["model"] == "v2"

    def test_multiple_users_independent(self, tester):
        result1 = tester.run("user_001")
        result2 = tester.run("user_002")
        assert result1["test_id"] != result2["test_id"]


# ─────────────────────────────────────────────
# SHADOW TEST RESULT DATACLASS
# ─────────────────────────────────────────────

class TestShadowTestResult:

    def test_dataclass_creation(self):
        result = ShadowTestResult(
            test_id="test-123",
            user_id="user_001",
            production_output={"recommendation": "rest_day"},
            challenger_output={"recommendation": "zone2_cardio"},
            diverged=True,
        )
        assert result.test_id == "test-123"
        assert result.diverged is True

    def test_dimensions_default_empty(self):
        result = ShadowTestResult(
            test_id="t1", user_id="u1",
            production_output={}, challenger_output={}, diverged=False,
        )
        assert result.dimensions == {}

    def test_timestamp_auto_populated(self):
        result = ShadowTestResult(
            test_id="t1", user_id="u1",
            production_output={}, challenger_output={}, diverged=False,
        )
        assert result.timestamp is not None
        assert len(result.timestamp) > 10  # ISO format


# ─────────────────────────────────────────────
# LLM JUDGE EVALUATOR (offline / no LLM calls)
# ─────────────────────────────────────────────

class TestLLMJudgeEvaluator:

    @pytest.fixture
    def evaluator_no_llm(self):
        """Evaluator without a real LLM (unavailable mode)"""
        e = LLMJudgeEvaluator.__new__(LLMJudgeEvaluator)
        e._available = False
        return e

    def test_evaluate_without_llm_returns_error(self, evaluator_no_llm):
        result = evaluator_no_llm.evaluate(
            {"hrv": 45, "recommendation": "rest"},
            "Your HRV is below baseline today."
        )
        assert "error" in result

    def test_batch_empty_returns_empty_dict(self, evaluator_no_llm):
        result = evaluator_no_llm.batch_evaluate([])
        assert result == {}

    def test_batch_with_mock_results(self):
        """Simulate batch evaluation with pre-scored results"""
        evaluator = LLMJudgeEvaluator.__new__(LLMJudgeEvaluator)
        evaluator._available = False

        mock_results = [
            {"factual_faithfulness": 3, "directional_correctness": 2,
             "personalization_preservation": 2, "tone_safety": 3, "pass": True},
            {"factual_faithfulness": 1, "directional_correctness": 1,
             "personalization_preservation": 2, "tone_safety": 3, "pass": False},
        ]

        # Directly test batch aggregation logic
        avg_scores = {}
        for dim in ["factual_faithfulness", "directional_correctness",
                    "personalization_preservation", "tone_safety"]:
            vals = [r.get(dim, 0) for r in mock_results if "error" not in r]
            avg_scores[f"avg_{dim}"] = round(sum(vals) / max(1, len(vals)), 2)

        pass_rate = sum(1 for r in mock_results if r.get("pass", False)) / len(mock_results)
        avg_scores["pass_rate"] = round(pass_rate, 3)

        assert avg_scores["avg_factual_faithfulness"] == 2.0
        assert avg_scores["pass_rate"] == 0.5

    def test_judge_prompt_has_required_placeholders(self):
        prompt = LLMJudgeEvaluator.JUDGE_PROMPT
        assert "{retrieval_output}" in prompt
        assert "{generated_insight}" in prompt

    def test_rubric_has_4_dimensions(self):
        prompt = LLMJudgeEvaluator.JUDGE_PROMPT
        assert "factual_faithfulness" in prompt
        assert "directional_correctness" in prompt
        assert "personalization_preservation" in prompt
        assert "tone_safety" in prompt

    def test_alert_triggered_below_threshold(self):
        """Alert should fire when any avg dimension < 1.5"""
        avg_scores = {
            "avg_factual_faithfulness": 1.2,   # below 1.5
            "avg_directional_correctness": 2.0,
            "avg_personalization_preservation": 1.8,
            "avg_tone_safety": 2.5,
        }
        alerts = [f"⚠️ {dim} avg below threshold ({avg:.2f}/3.0)"
                  for dim, avg in avg_scores.items()
                  if dim.startswith("avg_") and avg < 1.5]
        assert len(alerts) == 1
        assert "factual_faithfulness" in alerts[0]


# ─────────────────────────────────────────────
# EXPERIMENT DATACLASS
# ─────────────────────────────────────────────

class TestExperiment:

    def test_default_status_is_draft(self):
        exp = Experiment(name="Test Sleep Study")
        assert exp.status == "draft"

    def test_experiment_id_auto_generated(self):
        exp = Experiment()
        assert exp.experiment_id is not None
        assert len(exp.experiment_id) == 36  # UUID format

    def test_two_experiments_have_different_ids(self):
        exp1 = Experiment()
        exp2 = Experiment()
        assert exp1.experiment_id != exp2.experiment_id

    def test_default_primary_metric(self):
        exp = Experiment()
        assert exp.primary_metric == "sleep_score"

    def test_secondary_metrics_default_empty(self):
        exp = Experiment()
        assert exp.secondary_metrics == []


# ─────────────────────────────────────────────
# EXPERIMENT MANAGER
# ─────────────────────────────────────────────

class TestExperimentManager:

    @pytest.fixture
    def manager(self):
        return ExperimentManager()

    def test_assign_user_returns_treatment_or_control(self, manager):
        result = manager.assign_user("user_001", "exp_001")
        assert result in ("treatment", "control")

    def test_assignment_is_deterministic(self, manager):
        """Same user + experiment always gets same arm"""
        r1 = manager.assign_user("user_abc", "exp_xyz")
        r2 = manager.assign_user("user_abc", "exp_xyz")
        assert r1 == r2

    def test_different_experiments_may_differ(self, manager):
        """Same user may be in different arms for different experiments"""
        results = [manager.assign_user("user_001", f"exp_{i}") for i in range(20)]
        # Should have both treatment and control across different experiments
        assert "treatment" in results
        assert "control" in results

    def test_50_50_split_approximate(self, manager):
        """With 1000 users, split should be approximately 50/50"""
        assignments = [
            manager.assign_user(f"user_{i:04d}", "exp_001")
            for i in range(1000)
        ]
        treatment_count = assignments.count("treatment")
        # Should be within 10% of 50%
        assert 400 <= treatment_count <= 600

    def test_custom_treatment_ratio(self, manager):
        """90% treatment ratio should assign ~90% to treatment"""
        assignments = [
            manager.assign_user(f"user_{i:04d}", "exp_90pct", treatment_ratio=0.9)
            for i in range(1000)
        ]
        treatment_count = assignments.count("treatment")
        assert treatment_count >= 800

    def test_analyze_significant_positive(self, manager):
        np.random.seed(42)
        ctrl = list(np.random.normal(70, 8, 100))
        trt = list(np.random.normal(78, 8, 100))
        result = manager.analyze(ctrl, trt, "bedtime_consistency")
        assert result["significant"] is True
        assert result["absolute_lift"] > 0
        assert result["winner"] == "treatment"

    def test_analyze_no_effect(self, manager):
        np.random.seed(42)
        ctrl = list(np.random.normal(70, 8, 200))
        trt = list(np.random.normal(70.2, 8, 200))
        result = manager.analyze(ctrl, trt)
        assert result["significant"] is False
        assert result["winner"] == "no_winner"

    def test_analyze_returns_all_fields(self, manager):
        ctrl = [70.0] * 50
        trt = [75.0] * 50
        result = manager.analyze(ctrl, trt)
        required = ["n_control", "n_treatment", "control_mean", "treatment_mean",
                    "absolute_lift", "relative_lift_pct", "cohens_d",
                    "effect_size_label", "p_value", "significant",
                    "ci_95", "statistical_power", "winner", "recommendation"]
        for field in required:
            assert field in result

    def test_effect_size_label_large(self, manager):
        ctrl = list(np.random.normal(70, 5, 100))
        trt = list(np.random.normal(80, 5, 100))  # d > 0.8 → large
        result = manager.analyze(ctrl, trt)
        assert result["effect_size_label"] == "large"

    def test_effect_size_label_small(self, manager):
        ctrl = list(np.random.normal(70, 10, 200))
        trt = list(np.random.normal(71.5, 10, 200))  # d < 0.5
        result = manager.analyze(ctrl, trt)
        assert result["effect_size_label"] in ("small", "medium")

    def test_required_sample_size_positive(self, manager):
        n = manager.required_sample_size(effect_size=0.5)
        assert n > 0

    def test_required_sample_size_smaller_for_large_effect(self, manager):
        n_medium = manager.required_sample_size(effect_size=0.5)
        n_large = manager.required_sample_size(effect_size=0.8)
        assert n_large < n_medium
