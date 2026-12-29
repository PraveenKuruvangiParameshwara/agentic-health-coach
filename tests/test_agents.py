"""
Tests: agents/sleep_agent/sleep_agent.py
        agents/nutrition_agent/womens_health_agent.py
Covers SleepAgent, WomensHealthAgent — analysis, recommendations, cycle phases.
"""
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.sleep_agent.sleep_agent import SleepAgent
from agents.nutrition_agent.womens_health_agent import WomensHealthAgent, CYCLE_PHASE_GUIDANCE


# ─────────────────────────────────────────────
# SLEEP AGENT
# ─────────────────────────────────────────────

class TestSleepAgent:

    @pytest.fixture
    def agent(self):
        return SleepAgent()

    @pytest.fixture
    def good_state(self):
        return {
            "physiological": {
                "sleep_score_ema": 84.0,
                "sleep_debt_7d": 1.2,
                "avg_deep_minutes_7d": 95.0,
                "avg_rem_minutes_7d": 105.0,
            }
        }

    @pytest.fixture
    def poor_state(self):
        return {
            "physiological": {
                "sleep_score_ema": 52.0,
                "sleep_debt_7d": 7.5,
                "avg_deep_minutes_7d": 38.0,
                "avg_rem_minutes_7d": 62.0,
            }
        }

    def test_analyze_returns_string(self, agent, good_state):
        result = agent.analyze(good_state, "How was my sleep?")
        assert isinstance(result, str)

    def test_analyze_contains_sleep_score(self, agent, good_state):
        result = agent.analyze(good_state, "How was my sleep?")
        assert "84" in result or "Sleep Score" in result

    def test_poor_sleep_triggers_high_priority_message(self, agent, poor_state):
        result = agent.analyze(poor_state, "My sleep is bad")
        assert "HIGH PRIORITY" in result or "significant" in result.lower()

    def test_good_sleep_not_alarming(self, agent, good_state):
        result = agent.analyze(good_state, "How am I doing?")
        assert "HIGH PRIORITY" not in result

    def test_recommendations_present(self, agent, poor_state):
        result = agent.analyze(poor_state, "Help me sleep better")
        assert "Recommendation" in result or "•" in result

    def test_high_debt_recommends_earlier_bedtime(self, agent):
        high_debt_state = {
            "physiological": {
                "sleep_score_ema": 65.0,
                "sleep_debt_7d": 5.5,
                "avg_deep_minutes_7d": 60.0,
                "avg_rem_minutes_7d": 75.0,
            }
        }
        result = agent.analyze(high_debt_state, "sleep advice")
        assert "bedtime" in result.lower() or "earlier" in result.lower()

    def test_low_deep_recommends_temperature(self, agent):
        low_deep_state = {
            "physiological": {
                "sleep_score_ema": 68.0,
                "sleep_debt_7d": 2.0,
                "avg_deep_minutes_7d": 40.0,  # low deep sleep
                "avg_rem_minutes_7d": 90.0,
            }
        }
        result = agent.analyze(low_deep_state, "sleep advice")
        assert "67" in result or "temperature" in result.lower() or "65" in result

    def test_generate_recommendation_returns_string(self, agent):
        result = agent._generate_recommendation(debt=2.0, deep=70.0, rem=80.0)
        assert isinstance(result, str)

    def test_no_debt_no_bedtime_rec(self, agent):
        result = agent._generate_recommendation(debt=0.0, deep=95.0, rem=105.0)
        assert "consistent" in result.lower() or "Maintain" in result

    def test_empty_state_does_not_crash(self, agent):
        result = agent.analyze({}, "What is my sleep like?")
        assert isinstance(result, str)


# ─────────────────────────────────────────────
# WOMEN'S HEALTH AGENT
# ─────────────────────────────────────────────

class TestWomensHealthAgent:

    @pytest.fixture
    def agent(self):
        return WomensHealthAgent()

    @pytest.fixture
    def female_state(self):
        return {
            "identity": {"sex": "female", "age": 28},
            "physiological": {
                "hrv_trend": "stable",
                "readiness_ema": 76.0,
            }
        }

    @pytest.fixture
    def male_state(self):
        return {
            "identity": {"sex": "male", "age": 32},
            "physiological": {"hrv_trend": "stable", "readiness_ema": 75.0},
        }

    def test_analyze_returns_string_for_female(self, agent, female_state):
        result = agent.analyze(female_state, {"cycle_phase": "follicular", "cycle_day": 8})
        assert isinstance(result, str)

    def test_non_female_returns_informational_message(self, agent, male_state):
        result = agent.analyze(male_state)
        assert "female" in result.lower() or "women" in result.lower()

    def test_follicular_phase_included(self, agent, female_state):
        result = agent.analyze(female_state, {"cycle_phase": "follicular", "cycle_day": 8})
        assert "Follicular" in result or "follicular" in result

    def test_luteal_phase_shows_warning_about_hrv(self, agent, female_state):
        result = agent.analyze(female_state, {"cycle_phase": "luteal", "cycle_day": 20})
        assert "HRV" in result or "progesterone" in result.lower()

    def test_cycle_day_shown_in_output(self, agent, female_state):
        result = agent.analyze(female_state, {"cycle_phase": "menstrual", "cycle_day": 3})
        assert "3" in result

    def test_all_phases_produce_output(self, agent, female_state):
        for phase in ["menstrual", "follicular", "ovulatory", "luteal"]:
            result = agent.analyze(female_state, {"cycle_phase": phase, "cycle_day": 7})
            assert isinstance(result, str)
            assert len(result) > 50

    def test_predict_next_period_returns_string(self, agent):
        result = agent.predict_next_period("2024-01-01", avg_cycle_length=28)
        assert isinstance(result, str)
        assert "2024-01-29" in result

    def test_predict_next_period_shows_days_away(self, agent):
        from datetime import date
        last = (date.today() - __import__("datetime").timedelta(days=14)).isoformat()
        result = agent.predict_next_period(last, avg_cycle_length=28)
        assert "14" in result or "days" in result.lower()

    def test_predict_next_period_invalid_date(self, agent):
        result = agent.predict_next_period("not-a-date")
        assert "Unable" in result or "please" in result.lower()


# ─────────────────────────────────────────────
# CYCLE PHASE GUIDANCE CATALOG
# ─────────────────────────────────────────────

class TestCyclePhaseGuidance:

    def test_all_4_phases_defined(self):
        assert "menstrual" in CYCLE_PHASE_GUIDANCE
        assert "follicular" in CYCLE_PHASE_GUIDANCE
        assert "ovulatory" in CYCLE_PHASE_GUIDANCE
        assert "luteal" in CYCLE_PHASE_GUIDANCE

    def test_each_phase_has_required_fields(self):
        required = ["phase_days", "hormones", "energy", "training_rec",
                    "sleep_note", "nutrition", "hrv_note"]
        for phase, guidance in CYCLE_PHASE_GUIDANCE.items():
            for field in required:
                assert field in guidance, f"Phase '{phase}' missing field '{field}'"

    def test_guidance_values_are_strings(self):
        for phase, guidance in CYCLE_PHASE_GUIDANCE.items():
            for field, value in guidance.items():
                assert isinstance(value, str), f"Phase '{phase}.{field}' is not a string"

    def test_follicular_is_best_training_phase(self):
        """Follicular phase should mention high intensity or peak performance"""
        guidance = CYCLE_PHASE_GUIDANCE["follicular"]
        combined = guidance["training_rec"] + guidance["energy"]
        assert any(word in combined.lower() for word in
                   ["high", "intense", "peak", "pr", "performance", "increasing"])

    def test_luteal_mentions_temperature_rise(self):
        guidance = CYCLE_PHASE_GUIDANCE["luteal"]
        combined = guidance["hrv_note"] + guidance["sleep_note"]
        assert "temperature" in combined.lower() or "0.3" in combined
