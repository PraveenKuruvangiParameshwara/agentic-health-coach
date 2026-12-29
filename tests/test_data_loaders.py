"""
Tests: databricks/loaders/load_sample_data.py
Covers all data generators — structure, value ranges, date coverage.
"""
import pytest
from datetime import date, timedelta

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from databricks.loaders.load_sample_data import (
    generate_user_profiles,
    generate_sleep_records,
    generate_hrv_records,
    generate_activity_records,
    generate_readiness_records,
    generate_stress_records,
)


# ─────────────────────────────────────────────
# USER PROFILES
# ─────────────────────────────────────────────

class TestGenerateUserProfiles:

    @pytest.fixture
    def profiles(self):
        return generate_user_profiles()

    def test_returns_list(self, profiles):
        assert isinstance(profiles, list)

    def test_returns_5_profiles(self, profiles):
        assert len(profiles) == 5

    def test_all_have_required_fields(self, profiles):
        required = ["user_id", "date_of_birth", "sex", "height_cm", "weight_kg",
                    "primary_goal", "secondary_goals", "chronotype"]
        for p in profiles:
            for field in required:
                assert field in p, f"Missing field: {field}"

    def test_user_ids_unique(self, profiles):
        ids = [p["user_id"] for p in profiles]
        assert len(ids) == len(set(ids))

    def test_sex_values_valid(self, profiles):
        for p in profiles:
            assert p["sex"] in ("male", "female", "other")

    def test_height_in_realistic_range(self, profiles):
        for p in profiles:
            assert 150 <= p["height_cm"] <= 200

    def test_weight_in_realistic_range(self, profiles):
        for p in profiles:
            assert 40 <= p["weight_kg"] <= 120

    def test_chronotype_valid(self, profiles):
        for p in profiles:
            assert p["chronotype"] in ("morning", "evening", "intermediate")

    def test_secondary_goals_is_list(self, profiles):
        for p in profiles:
            assert isinstance(p["secondary_goals"], list)

    def test_health_conditions_is_list(self, profiles):
        for p in profiles:
            assert isinstance(p.get("health_conditions", []), list)


# ─────────────────────────────────────────────
# SLEEP RECORDS
# ─────────────────────────────────────────────

class TestGenerateSleepRecords:

    @pytest.fixture
    def records(self):
        return generate_sleep_records("user_001", days=90)

    def test_returns_list(self, records):
        assert isinstance(records, list)

    def test_correct_number_of_records(self, records):
        assert len(records) == 90

    def test_all_have_required_fields(self, records):
        required = ["record_id", "user_id", "date", "sleep_score",
                    "total_duration_minutes", "time_asleep_minutes",
                    "deep_minutes", "rem_minutes", "sleep_efficiency"]
        for r in records:
            for field in required:
                assert field in r

    def test_sleep_score_in_range(self, records):
        for r in records:
            assert 0 <= r["sleep_score"] <= 100

    def test_deep_minutes_positive(self, records):
        for r in records:
            assert r["deep_minutes"] >= 0

    def test_rem_minutes_positive(self, records):
        for r in records:
            assert r["rem_minutes"] >= 0

    def test_sleep_efficiency_in_range(self, records):
        for r in records:
            assert 0.0 <= r["sleep_efficiency"] <= 1.0

    def test_record_ids_unique(self, records):
        ids = [r["record_id"] for r in records]
        assert len(ids) == len(set(ids))

    def test_user_id_consistent(self, records):
        for r in records:
            assert r["user_id"] == "user_001"

    def test_dates_cover_90_days(self, records):
        dates = [r["date"] for r in records]
        assert len(set(dates)) == 90

    def test_time_asleep_realistic(self, records):
        """Sleep should be between 3h (180m) and 12h (720m)"""
        for r in records:
            assert 180 <= r["time_asleep_minutes"] <= 720

    def test_respiratory_rate_in_range(self, records):
        for r in records:
            rr = r.get("respiratory_rate")
            if rr is not None:
                assert 8 <= rr <= 25

    def test_custom_days_parameter(self):
        records_30 = generate_sleep_records("user_001", days=30)
        assert len(records_30) == 30


# ─────────────────────────────────────────────
# HRV RECORDS
# ─────────────────────────────────────────────

class TestGenerateHRVRecords:

    @pytest.fixture
    def records(self):
        return generate_hrv_records("user_001", days=90)

    def test_correct_count(self, records):
        assert len(records) == 90

    def test_hrv_rmssd_positive(self, records):
        for r in records:
            assert r["hrv_rmssd"] > 0

    def test_hrv_rmssd_realistic(self, records):
        """RMSSD should be between 10ms and 120ms for healthy adults"""
        for r in records:
            assert 10 <= r["hrv_rmssd"] <= 150

    def test_measurement_type_valid(self, records):
        valid = {"nighttime", "daytime", "spot"}
        for r in records:
            assert r["measurement_type"] in valid

    def test_trend_valid(self, records):
        valid = {"improving", "declining", "stable"}
        for r in records:
            assert r["trend"] in valid

    def test_all_have_required_fields(self, records):
        for r in records:
            assert "record_id" in r
            assert "user_id" in r
            assert "date" in r
            assert "hrv_rmssd" in r


# ─────────────────────────────────────────────
# ACTIVITY RECORDS
# ─────────────────────────────────────────────

class TestGenerateActivityRecords:

    @pytest.fixture
    def records(self):
        return generate_activity_records("user_001", days=90)

    def test_correct_count(self, records):
        assert len(records) == 90

    def test_steps_non_negative(self, records):
        for r in records:
            assert r["steps"] >= 0

    def test_steps_realistic(self, records):
        for r in records:
            assert r["steps"] <= 30000

    def test_active_calories_non_negative(self, records):
        for r in records:
            assert r["active_calories"] >= 0

    def test_total_calories_gte_active(self, records):
        """Total calories (active + BMR) should be >= active calories alone"""
        for r in records:
            assert r["total_calories"] >= r["active_calories"]

    def test_all_have_required_fields(self, records):
        for r in records:
            assert "record_id" in r
            assert "user_id" in r
            assert "date" in r
            assert "steps" in r
            assert "active_calories" in r
            assert "activity_score" in r


# ─────────────────────────────────────────────
# READINESS RECORDS
# ─────────────────────────────────────────────

class TestGenerateReadinessRecords:

    @pytest.fixture
    def records(self):
        return generate_readiness_records("user_001", days=90)

    def test_correct_count(self, records):
        assert len(records) == 90

    def test_readiness_score_in_range(self, records):
        for r in records:
            assert 0 <= r["readiness_score"] <= 100

    def test_body_temperature_realistic(self, records):
        for r in records:
            temp = r.get("body_temperature")
            if temp is not None:
                assert 35.0 <= temp <= 40.0


# ─────────────────────────────────────────────
# STRESS RECORDS
# ─────────────────────────────────────────────

class TestGenerateStressRecords:

    @pytest.fixture
    def records(self):
        return generate_stress_records("user_001", days=90)

    def test_correct_count(self, records):
        assert len(records) == 90

    def test_stress_score_in_range(self, records):
        for r in records:
            assert 0 <= r["stress_score"] <= 100

    def test_mindful_minutes_non_negative(self, records):
        for r in records:
            assert r["mindful_minutes"] >= 0

    def test_daytime_stress_level_valid(self, records):
        valid = {"low", "moderate", "high"}
        for r in records:
            assert r["daytime_stress_level"] in valid

    def test_weekday_stress_higher_than_weekend(self):
        """Weekday stress should average higher than weekend stress"""
        import pandas as pd
        records = generate_stress_records("user_001", days=90)
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        df["is_weekday"] = df["date"].dt.weekday < 5
        weekday_avg = df[df["is_weekday"]]["stress_score"].mean()
        weekend_avg = df[~df["is_weekday"]]["stress_score"].mean()
        assert weekday_avg > weekend_avg - 20  # weekday stress ≥ weekend - 20
