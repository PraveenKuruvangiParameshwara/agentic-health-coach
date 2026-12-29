"""
Tests: app/schemas/health_schemas.py
Covers all Pydantic models — validation, enums, field constraints, defaults.
"""
import pytest
from datetime import date, datetime
from pydantic import ValidationError

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.schemas.health_schemas import (
    UserProfile, SleepRecord, HRVRecord, ActivityRecord, WorkoutRecord,
    ReadinessRecord, BiometricsRecord, StressRecord, CycleRecord,
    UserState, HealthInsight, ChatRequest, ChatResponse, APIResponse,
    SleepStage, WorkoutType, HealthGoal, Sex, SleepStageData,
)


# ─────────────────────────────────────────────
# ENUM TESTS
# ─────────────────────────────────────────────

class TestEnums:

    def test_sleep_stage_values(self):
        assert SleepStage.AWAKE == "awake"
        assert SleepStage.REM == "rem"
        assert SleepStage.LIGHT == "light"
        assert SleepStage.DEEP == "deep"

    def test_workout_type_values(self):
        assert WorkoutType.RUNNING == "running"
        assert WorkoutType.YOGA == "yoga"
        assert WorkoutType.STRENGTH == "strength"

    def test_health_goal_values(self):
        assert HealthGoal.SLEEP_QUALITY == "sleep_quality"
        assert HealthGoal.STRESS_REDUCTION == "stress_reduction"
        assert HealthGoal.HEART_HEALTH == "heart_health"

    def test_sex_values(self):
        assert Sex.MALE == "male"
        assert Sex.FEMALE == "female"
        assert Sex.OTHER == "other"

    def test_invalid_sleep_stage_raises(self):
        with pytest.raises(ValidationError):
            SleepStageData(stage="coma", duration_minutes=60, percentage=0.2)


# ─────────────────────────────────────────────
# USER PROFILE TESTS
# ─────────────────────────────────────────────

class TestUserProfile:

    def test_valid_profile(self):
        p = UserProfile(
            user_id="user_001",
            date_of_birth=date(1990, 3, 15),
            sex=Sex.FEMALE,
            height_cm=165.0,
            weight_kg=62.0,
        )
        assert p.user_id == "user_001"
        assert p.sex == Sex.FEMALE
        assert p.primary_goal == HealthGoal.SLEEP_QUALITY  # default

    def test_height_below_minimum_raises(self):
        with pytest.raises(ValidationError):
            UserProfile(
                user_id="u1",
                date_of_birth=date(1990, 1, 1),
                sex=Sex.MALE,
                height_cm=50.0,  # below ge=100
                weight_kg=70.0,
            )

    def test_height_above_maximum_raises(self):
        with pytest.raises(ValidationError):
            UserProfile(
                user_id="u1",
                date_of_birth=date(1990, 1, 1),
                sex=Sex.MALE,
                height_cm=300.0,  # above le=250
                weight_kg=70.0,
            )

    def test_weight_below_minimum_raises(self):
        with pytest.raises(ValidationError):
            UserProfile(
                user_id="u1",
                date_of_birth=date(1990, 1, 1),
                sex=Sex.MALE,
                height_cm=170.0,
                weight_kg=10.0,  # below ge=20
            )

    def test_secondary_goals_default_empty(self):
        p = UserProfile(
            user_id="u2",
            date_of_birth=date(1985, 7, 22),
            sex=Sex.MALE,
            height_cm=180.0,
            weight_kg=80.0,
        )
        assert p.secondary_goals == []
        assert p.health_conditions == []

    def test_profile_with_all_fields(self):
        p = UserProfile(
            user_id="u3",
            date_of_birth=date(1995, 11, 8),
            sex=Sex.FEMALE,
            height_cm=168.0,
            weight_kg=58.0,
            primary_goal=HealthGoal.STRESS_REDUCTION,
            secondary_goals=[HealthGoal.SLEEP_QUALITY, HealthGoal.HEART_HEALTH],
            chronotype="evening",
            health_conditions=["anxiety"],
            medications=["sertraline"],
        )
        assert p.primary_goal == HealthGoal.STRESS_REDUCTION
        assert len(p.secondary_goals) == 2
        assert "anxiety" in p.health_conditions


# ─────────────────────────────────────────────
# SLEEP RECORD TESTS
# ─────────────────────────────────────────────

class TestSleepRecord:

    def test_valid_sleep_record(self):
        r = SleepRecord(
            record_id="rec_001",
            user_id="user_001",
            date=date(2024, 1, 15),
            start_time=datetime(2024, 1, 14, 23, 0),
            end_time=datetime(2024, 1, 15, 7, 0),
            total_duration_minutes=480,
            time_asleep_minutes=445,
            sleep_score=82,
            sleep_efficiency=0.93,
        )
        assert r.sleep_score == 82
        assert r.sleep_efficiency == 0.93

    def test_sleep_score_bounds(self):
        # Score at boundary: 0 is valid
        r = SleepRecord(
            record_id="r1", user_id="u1", date=date.today(),
            start_time=datetime.now(), end_time=datetime.now(),
            total_duration_minutes=480, time_asleep_minutes=440,
            sleep_score=0, sleep_efficiency=0.85,
        )
        assert r.sleep_score == 0

    def test_sleep_score_above_100_raises(self):
        with pytest.raises(ValidationError):
            SleepRecord(
                record_id="r1", user_id="u1", date=date.today(),
                start_time=datetime.now(), end_time=datetime.now(),
                total_duration_minutes=480, time_asleep_minutes=440,
                sleep_score=101, sleep_efficiency=0.85,
            )

    def test_sleep_efficiency_range(self):
        with pytest.raises(ValidationError):
            SleepRecord(
                record_id="r1", user_id="u1", date=date.today(),
                start_time=datetime.now(), end_time=datetime.now(),
                total_duration_minutes=480, time_asleep_minutes=440,
                sleep_score=75, sleep_efficiency=1.5,  # above le=1
            )

    def test_optional_fields_default_none(self):
        r = SleepRecord(
            record_id="r1", user_id="u1", date=date.today(),
            start_time=datetime.now(), end_time=datetime.now(),
            total_duration_minutes=480, time_asleep_minutes=440,
            sleep_score=75, sleep_efficiency=0.88,
        )
        assert r.respiratory_rate is None
        assert r.hrv_avg is None
        assert r.temperature_delta is None


# ─────────────────────────────────────────────
# HRV RECORD TESTS
# ─────────────────────────────────────────────

class TestHRVRecord:

    def test_valid_hrv_record(self):
        r = HRVRecord(
            record_id="hrv_001",
            user_id="user_001",
            date=date(2024, 1, 15),
            hrv_rmssd=48.5,
        )
        assert r.hrv_rmssd == 48.5
        assert r.measurement_type == "nighttime"  # default

    def test_hrv_trend_values(self):
        for trend in ["improving", "declining", "stable"]:
            r = HRVRecord(
                record_id="r1", user_id="u1", date=date.today(),
                hrv_rmssd=45.0, trend=trend,
            )
            assert r.trend == trend

    def test_invalid_trend_raises(self):
        with pytest.raises(ValidationError):
            HRVRecord(
                record_id="r1", user_id="u1", date=date.today(),
                hrv_rmssd=45.0, trend="unknown",
            )


# ─────────────────────────────────────────────
# ACTIVITY & WORKOUT TESTS
# ─────────────────────────────────────────────

class TestActivityRecord:

    def test_valid_activity_record(self):
        r = ActivityRecord(
            record_id="act_001",
            user_id="user_001",
            date=date(2024, 1, 15),
            steps=8432,
            active_calories=387.0,
            activity_score=72,
        )
        assert r.steps == 8432
        assert r.activity_score == 72

    def test_score_below_0_raises(self):
        with pytest.raises(ValidationError):
            ActivityRecord(
                record_id="a1", user_id="u1", date=date.today(),
                activity_score=-1,
            )

    def test_score_above_100_raises(self):
        with pytest.raises(ValidationError):
            ActivityRecord(
                record_id="a1", user_id="u1", date=date.today(),
                activity_score=101,
            )

    def test_defaults_are_zero(self):
        r = ActivityRecord(
            record_id="a1", user_id="u1", date=date.today(),
            activity_score=50,
        )
        assert r.steps == 0
        assert r.active_calories == 0.0


class TestWorkoutRecord:

    def test_valid_workout(self):
        r = WorkoutRecord(
            record_id="w1", user_id="u1", date=date.today(),
            start_time=datetime.now(), end_time=datetime.now(),
            workout_type=WorkoutType.RUNNING,
            duration_minutes=45.0,
            active_calories=350.0,
        )
        assert r.workout_type == WorkoutType.RUNNING

    def test_source_default(self):
        r = WorkoutRecord(
            record_id="w1", user_id="u1", date=date.today(),
            start_time=datetime.now(), end_time=datetime.now(),
            workout_type=WorkoutType.YOGA,
            duration_minutes=30.0,
            active_calories=100.0,
        )
        assert r.source == "manual"


# ─────────────────────────────────────────────
# HEALTH INSIGHT TESTS
# ─────────────────────────────────────────────

class TestHealthInsight:

    def test_valid_insight(self):
        i = HealthInsight(
            insight_id="ins_001",
            user_id="user_001",
            category="sleep",
            title="Your Sleep Overview",
            summary="Sleep score is 78/100.",
            detailed_explanation="Your deep sleep was optimal at 90 minutes.",
            confidence_score=0.82,
        )
        assert i.severity == "good"  # default
        assert i.confidence_score == 0.82

    def test_confidence_above_1_raises(self):
        with pytest.raises(ValidationError):
            HealthInsight(
                insight_id="i1", user_id="u1",
                category="sleep", title="Test",
                summary="Test", detailed_explanation="Test",
                confidence_score=1.5,
            )

    def test_confidence_below_0_raises(self):
        with pytest.raises(ValidationError):
            HealthInsight(
                insight_id="i1", user_id="u1",
                category="sleep", title="Test",
                summary="Test", detailed_explanation="Test",
                confidence_score=-0.1,
            )

    def test_severity_values(self):
        for sev in ["thriving", "good", "needs_attention", "concerning"]:
            i = HealthInsight(
                insight_id="i1", user_id="u1", category="sleep",
                title="T", summary="S", detailed_explanation="E",
                confidence_score=0.8, severity=sev,
            )
            assert i.severity == sev


# ─────────────────────────────────────────────
# API RESPONSE TESTS
# ─────────────────────────────────────────────

class TestAPIResponse:

    def test_success_response(self):
        r = APIResponse(success=True, data={"key": "value"}, message="OK")
        assert r.success is True
        assert r.error is None

    def test_error_response(self):
        r = APIResponse(success=False, error="Not found", message="Resource not found")
        assert r.success is False
        assert r.error == "Not found"

    def test_defaults(self):
        r = APIResponse(success=True)
        assert r.message == "OK"
        assert r.data is None


# ─────────────────────────────────────────────
# CHAT SCHEMAS TESTS
# ─────────────────────────────────────────────

class TestChatSchemas:

    def test_chat_request(self):
        r = ChatRequest(user_id="u1", message="How was my sleep?")
        assert r.user_id == "u1"
        assert r.context is None

    def test_chat_response(self):
        r = ChatResponse(
            user_id="u1",
            message="Your sleep score is 78/100.",
            agent_used="sleep_agent",
        )
        assert r.tools_called == []
        assert r.insights == []
