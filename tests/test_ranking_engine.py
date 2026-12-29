"""
Tests: pipelines/ranking/ranking_engine.py
Covers HealthRankingEngine, InterventionScore, 5-dimension scoring, retrieval filtering.
"""
import pytest
import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pipelines.ranking.ranking_engine import (
    HealthRankingEngine,
    InterventionScore,
    INTERVENTION_CATALOG,
)


# ─────────────────────────────────────────────
# INTERVENTION CATALOG TESTS
# ─────────────────────────────────────────────

class TestInterventionCatalog:

    def test_catalog_not_empty(self):
        assert len(INTERVENTION_CATALOG) > 0

    def test_all_have_required_fields(self):
        for item in INTERVENTION_CATALOG:
            assert "id" in item
            assert "category" in item
            assert "title" in item
            assert "difficulty" in item

    def test_difficulty_values_valid(self):
        valid = {"easy", "medium", "hard"}
        for item in INTERVENTION_CATALOG:
            assert item["difficulty"] in valid

    def test_category_values_valid(self):
        valid = {"sleep", "activity", "stress", "recovery", "metabolic"}
        for item in INTERVENTION_CATALOG:
            assert item["category"] in valid

    def test_all_ids_unique(self):
        ids = [item["id"] for item in INTERVENTION_CATALOG]
        assert len(ids) == len(set(ids))


# ─────────────────────────────────────────────
# INTERVENTION SCORE TESTS
# ─────────────────────────────────────────────

class TestInterventionScore:

    def test_compute_composite_weighted_correctly(self):
        score = InterventionScore(
            intervention_id="test",
            hrv_alignment=1.0,
            sleep_alignment=1.0,
            goal_alignment=1.0,
            readiness_alignment=1.0,
            effort_fit=1.0,
        )
        score.compute_composite()
        # 0.25 + 0.25 + 0.20 + 0.20 + 0.10 = 1.0
        assert abs(score.composite - 1.0) < 1e-9

    def test_zero_scores_give_zero_composite(self):
        score = InterventionScore(intervention_id="test")
        score.compute_composite()
        assert score.composite == 0.0

    def test_composite_rounds_to_4_decimals(self):
        score = InterventionScore(
            intervention_id="test",
            hrv_alignment=0.7,
            sleep_alignment=0.8,
            goal_alignment=0.6,
            readiness_alignment=0.75,
            effort_fit=0.9,
        )
        score.compute_composite()
        # Check it has at most 4 decimal places
        assert score.composite == round(score.composite, 4)

    def test_weights_sum_to_one(self):
        total = sum(InterventionScore.WEIGHTS.values())
        assert abs(total - 1.0) < 1e-9


# ─────────────────────────────────────────────
# RANKING ENGINE — CORE TESTS
# ─────────────────────────────────────────────

class TestHealthRankingEngine:

    @pytest.fixture
    def engine(self):
        return HealthRankingEngine()

    @pytest.fixture
    def healthy_features(self):
        return {
            "hrv_pct_change": 0.08,
            "sleep_debt_7d": 1.5,
            "readiness_ema": 82.0,
            "avg_stress_7d": 35.0,
            "primary_goal": "sleep_quality",
        }

    @pytest.fixture
    def low_hrv_features(self):
        return {
            "hrv_pct_change": -0.28,
            "sleep_debt_7d": 4.0,
            "readiness_ema": 42.0,
            "avg_stress_7d": 70.0,
            "primary_goal": "sleep_quality",
        }

    @pytest.fixture
    def fitness_features(self):
        return {
            "hrv_pct_change": 0.10,
            "sleep_debt_7d": 0.5,
            "readiness_ema": 88.0,
            "avg_stress_7d": 25.0,
            "primary_goal": "fitness",
        }

    def test_rank_returns_list(self, engine, healthy_features):
        results = engine.rank(healthy_features, top_k=3)
        assert isinstance(results, list)

    def test_rank_returns_top_k(self, engine, healthy_features):
        for k in [1, 3, 5]:
            results = engine.rank(healthy_features, top_k=k)
            assert len(results) <= k

    def test_results_sorted_by_composite(self, engine, healthy_features):
        results = engine.rank(healthy_features, top_k=5)
        scores = [r["composite_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_each_result_has_required_fields(self, engine, healthy_features):
        results = engine.rank(healthy_features, top_k=3)
        for r in results:
            assert "intervention_id" in r
            assert "title" in r
            assert "category" in r
            assert "composite_score" in r
            assert "breakdown" in r
            assert "reasoning" in r

    def test_breakdown_has_all_5_dimensions(self, engine, healthy_features):
        results = engine.rank(healthy_features, top_k=3)
        for r in results:
            bd = r["breakdown"]
            assert "hrv_alignment" in bd
            assert "sleep_alignment" in bd
            assert "goal_alignment" in bd
            assert "readiness_alignment" in bd
            assert "effort_fit" in bd

    def test_composite_scores_in_range(self, engine, healthy_features):
        results = engine.rank(healthy_features, top_k=5)
        for r in results:
            assert 0.0 <= r["composite_score"] <= 1.0

    def test_low_hrv_restricts_to_recovery(self, engine, low_hrv_features):
        """When HRV drops 28%, only recovery/stress/sleep interventions should appear"""
        results = engine.rank(low_hrv_features, top_k=10)
        categories = {r["category"] for r in results}
        assert categories.issubset({"recovery", "stress", "sleep"})

    def test_category_filter_applied(self, engine, healthy_features):
        results = engine.rank(healthy_features, top_k=5, category_filter="sleep")
        for r in results:
            assert r["category"] == "sleep"

    def test_fitness_goal_boosts_activity_interventions(self, engine, fitness_features):
        results = engine.rank(fitness_features, top_k=5)
        # Activity interventions should score higher for fitness-goal users
        activity_scores = [r["composite_score"] for r in results if r["category"] == "activity"]
        non_activity_scores = [r["composite_score"] for r in results if r["category"] != "activity"]
        if activity_scores and non_activity_scores:
            assert max(activity_scores) >= min(non_activity_scores)

    def test_empty_features_does_not_crash(self, engine):
        results = engine.rank({}, top_k=3)
        assert isinstance(results, list)

    def test_reasoning_is_string(self, engine, healthy_features):
        results = engine.rank(healthy_features, top_k=3)
        for r in results:
            assert isinstance(r["reasoning"], str)


# ─────────────────────────────────────────────
# SCORING INDIVIDUAL DIMENSIONS
# ─────────────────────────────────────────────

class TestScoringDimensions:

    @pytest.fixture
    def engine(self):
        return HealthRankingEngine()

    def test_hrv_alignment_high_for_recovery_when_hrv_low(self, engine):
        """Recovery interventions should get high HRV alignment when HRV is declining"""
        recovery_intervention = {"id": "rest_day", "category": "recovery", "difficulty": "easy"}
        features = {"hrv_pct_change": -0.30, "sleep_debt_7d": 2.0,
                    "readiness_ema": 50.0, "avg_stress_7d": 40.0, "primary_goal": "recovery"}
        score = engine._score_intervention(recovery_intervention, features)
        assert score.hrv_alignment > 0.6

    def test_sleep_alignment_high_when_debt_high(self, engine):
        """Sleep interventions get higher alignment when sleep debt is high"""
        sleep_intervention = {"id": "consistent_bedtime", "category": "sleep", "difficulty": "easy"}
        high_debt = {"hrv_pct_change": 0.0, "sleep_debt_7d": 8.0,
                     "readiness_ema": 70.0, "avg_stress_7d": 40.0, "primary_goal": "sleep_quality"}
        low_debt = {"hrv_pct_change": 0.0, "sleep_debt_7d": 0.5,
                    "readiness_ema": 70.0, "avg_stress_7d": 40.0, "primary_goal": "sleep_quality"}
        high_score = engine._score_intervention(sleep_intervention, high_debt)
        low_score = engine._score_intervention(sleep_intervention, low_debt)
        assert high_score.sleep_alignment >= low_score.sleep_alignment

    def test_goal_alignment_perfect_when_category_matches_goal(self, engine):
        sleep_intervention = {"id": "consistent_bedtime", "category": "sleep", "difficulty": "easy"}
        features = {"hrv_pct_change": 0.0, "sleep_debt_7d": 2.0,
                    "readiness_ema": 75.0, "avg_stress_7d": 40.0, "primary_goal": "sleep_quality"}
        score = engine._score_intervention(sleep_intervention, features)
        assert score.goal_alignment == 0.9

    def test_effort_fit_easy_preferred_under_high_stress(self, engine):
        """Easy interventions should rank higher when stress is high"""
        easy = {"id": "cool_bedroom", "category": "sleep", "difficulty": "easy"}
        hard = {"id": "cold_exposure", "category": "recovery", "difficulty": "hard"}
        high_stress = {"hrv_pct_change": 0.0, "sleep_debt_7d": 1.0,
                       "readiness_ema": 70.0, "avg_stress_7d": 80.0, "primary_goal": "sleep_quality"}
        easy_score = engine._score_intervention(easy, high_stress)
        hard_score = engine._score_intervention(hard, high_stress)
        assert easy_score.effort_fit > hard_score.effort_fit
