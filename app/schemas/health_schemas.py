"""
MyOura - Health Data Schemas
All Pydantic models for health metrics, user profiles, and AI responses
"""
from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime, date
from enum import Enum


# ─────────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────────

class SleepStage(str, Enum):
    AWAKE = "awake"
    REM = "rem"
    LIGHT = "light"
    DEEP = "deep"


class WorkoutType(str, Enum):
    RUNNING = "running"
    WALKING = "walking"
    CYCLING = "cycling"
    SWIMMING = "swimming"
    STRENGTH = "strength"
    YOGA = "yoga"
    HIIT = "hiit"
    OTHER = "other"


class HealthGoal(str, Enum):
    SLEEP_QUALITY = "sleep_quality"
    STRESS_REDUCTION = "stress_reduction"
    FITNESS = "fitness"
    WEIGHT_MANAGEMENT = "weight_management"
    LONGEVITY = "longevity"
    METABOLIC_HEALTH = "metabolic_health"
    HEART_HEALTH = "heart_health"
    WOMENS_HEALTH = "womens_health"


class Sex(str, Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"


# ─────────────────────────────────────────────
# USER PROFILE
# ─────────────────────────────────────────────

class UserProfile(BaseModel):
    user_id: str
    date_of_birth: date
    sex: Sex
    height_cm: float = Field(ge=100, le=250)
    weight_kg: float = Field(ge=20, le=300)
    primary_goal: HealthGoal = HealthGoal.SLEEP_QUALITY
    secondary_goals: List[HealthGoal] = []
    chronotype: Literal["morning", "evening", "intermediate"] = "intermediate"
    health_conditions: List[str] = []
    medications: List[str] = []
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# SLEEP DATA
# ─────────────────────────────────────────────

class SleepStageData(BaseModel):
    stage: SleepStage
    duration_minutes: float
    percentage: float


class SleepRecord(BaseModel):
    record_id: str
    user_id: str
    date: date
    start_time: datetime
    end_time: datetime
    total_duration_minutes: float
    time_asleep_minutes: float
    sleep_score: int = Field(ge=0, le=100)
    stages: List[SleepStageData] = []
    awake_minutes: float = 0.0
    rem_minutes: float = 0.0
    light_minutes: float = 0.0
    deep_minutes: float = 0.0
    sleep_efficiency: float = Field(ge=0, le=1)
    respiratory_rate: Optional[float] = None
    avg_heart_rate: Optional[float] = None
    lowest_heart_rate: Optional[float] = None
    hrv_avg: Optional[float] = None
    temperature_delta: Optional[float] = None  # deviation from baseline
    restfulness: Optional[float] = None
    latency_minutes: Optional[float] = None


# ─────────────────────────────────────────────
# HEART RATE & HRV
# ─────────────────────────────────────────────

class HeartRateRecord(BaseModel):
    record_id: str
    user_id: str
    timestamp: datetime
    bpm: int = Field(ge=20, le=300)
    source: Literal["ring", "manual", "apple_health"] = "ring"


class HRVRecord(BaseModel):
    record_id: str
    user_id: str
    date: date
    hrv_rmssd: float  # Root Mean Square of Successive Differences (ms)
    hrv_sdnn: Optional[float] = None
    measurement_type: Literal["nighttime", "daytime", "spot"] = "nighttime"
    baseline_7d: Optional[float] = None
    baseline_30d: Optional[float] = None
    trend: Optional[Literal["improving", "declining", "stable"]] = None


# ─────────────────────────────────────────────
# ACTIVITY & MOVEMENT
# ─────────────────────────────────────────────

class WorkoutRecord(BaseModel):
    record_id: str
    user_id: str
    date: date
    start_time: datetime
    end_time: datetime
    workout_type: WorkoutType
    duration_minutes: float
    active_calories: float
    distance_km: Optional[float] = None
    avg_heart_rate: Optional[float] = None
    max_heart_rate: Optional[float] = None
    source: Literal["manual", "auto_detected", "apple_health"] = "manual"


class ActivityRecord(BaseModel):
    record_id: str
    user_id: str
    date: date
    steps: int = 0
    active_calories: float = 0.0
    total_calories: float = 0.0  # active + BMR
    bmr_calories: float = 0.0
    activity_score: int = Field(ge=0, le=100)
    sedentary_hours: float = 0.0
    low_activity_hours: float = 0.0
    medium_activity_hours: float = 0.0
    high_activity_hours: float = 0.0
    met_minutes: Optional[float] = None


# ─────────────────────────────────────────────
# READINESS & VITALS
# ─────────────────────────────────────────────

class ReadinessRecord(BaseModel):
    record_id: str
    user_id: str
    date: date
    readiness_score: int = Field(ge=0, le=100)
    hrv_balance: Optional[float] = None
    recovery_index: Optional[float] = None
    resting_heart_rate: Optional[float] = None
    body_temperature: Optional[float] = None
    temperature_deviation: Optional[float] = None
    previous_day_activity: Optional[float] = None
    sleep_balance: Optional[float] = None


class BiometricsRecord(BaseModel):
    record_id: str
    user_id: str
    date: date
    weight_kg: Optional[float] = None
    body_fat_percentage: Optional[float] = None
    bmi: Optional[float] = None
    blood_oxygen_spo2: Optional[float] = None  # percentage
    respiratory_rate: Optional[float] = None   # breaths per minute
    skin_temperature: Optional[float] = None   # celsius
    core_temperature: Optional[float] = None


# ─────────────────────────────────────────────
# STRESS & MENTAL HEALTH
# ─────────────────────────────────────────────

class StressRecord(BaseModel):
    record_id: str
    user_id: str
    date: date
    stress_score: int = Field(ge=0, le=100)  # 0=low, 100=high
    mindful_minutes: float = 0.0
    recovery_score: Optional[float] = None
    resilience_score: Optional[float] = None
    daytime_stress_level: Optional[Literal["low", "moderate", "high"]] = None


# ─────────────────────────────────────────────
# WOMEN'S HEALTH
# ─────────────────────────────────────────────

class CycleRecord(BaseModel):
    record_id: str
    user_id: str
    date: date
    cycle_day: Optional[int] = None
    cycle_phase: Optional[Literal["menstrual", "follicular", "ovulatory", "luteal"]] = None
    temperature_deviation: Optional[float] = None
    predicted_period_start: Optional[date] = None


# ─────────────────────────────────────────────
# USER STATE (longitudinal representation)
# ─────────────────────────────────────────────

class UserState(BaseModel):
    """Rich longitudinal user state — the personalization engine's input"""
    user_id: str
    computed_at: datetime = Field(default_factory=datetime.utcnow)

    # Physiological layer (rolling averages)
    sleep_debt_7d: float = 0.0          # hours of accumulated debt
    hrv_baseline_30d: Optional[float] = None
    hrv_trend: Optional[Literal["improving", "declining", "stable"]] = None
    avg_readiness_7d: Optional[float] = None
    avg_sleep_score_7d: Optional[float] = None
    resting_hr_baseline: Optional[float] = None
    temperature_trend: Optional[float] = None

    # Behavioral layer
    avg_steps_7d: float = 0.0
    avg_active_calories_7d: float = 0.0
    workout_frequency_7d: int = 0
    preferred_workout_types: List[WorkoutType] = []
    avg_mindful_minutes_7d: float = 0.0
    avg_bedtime: Optional[str] = None   # HH:MM
    avg_wake_time: Optional[str] = None

    # Goal layer
    primary_goal: HealthGoal = HealthGoal.SLEEP_QUALITY
    secondary_goals: List[HealthGoal] = []
    health_conditions: List[str] = []

    # Identity layer
    age: Optional[int] = None
    sex: Optional[Sex] = None
    chronotype: Optional[str] = None


# ─────────────────────────────────────────────
# AI RESPONSES
# ─────────────────────────────────────────────

class HealthInsight(BaseModel):
    insight_id: str
    user_id: str
    category: str  # sleep, activity, stress, heart, etc.
    title: str
    summary: str
    detailed_explanation: str
    recommendations: List[str] = []
    severity: Literal["thriving", "good", "needs_attention", "concerning"] = "good"
    confidence_score: float = Field(ge=0, le=1)
    data_sources: List[str] = []
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    llm_model: str = "gpt-4o"


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ChatRequest(BaseModel):
    user_id: str
    message: str
    context: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    user_id: str
    message: str
    agent_used: str
    tools_called: List[str] = []
    insights: List[HealthInsight] = []
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# API RESPONSES
# ─────────────────────────────────────────────

class APIResponse(BaseModel):
    success: bool
    data: Optional[Any] = None
    message: str = "OK"
    error: Optional[str] = None


class PaginatedResponse(BaseModel):
    items: List[Any]
    total: int
    page: int
    page_size: int
    has_next: bool


# ─────────────────────────────────────────────
# EXPLORE TAB SCHEMAS
# ─────────────────────────────────────────────

class ExploreSessionResponse(BaseModel):
    """A single Explore session returned by the API"""
    session_id: str
    title: str
    category: Literal["meditate", "breathe", "sleep", "learn"]
    session_type: Literal["meditation", "breathing", "sleep_story", "sleep_meditation", "video"]
    duration_minutes: int
    provider: Literal["oura", "headspace"]
    intents: List[str] = []
    description: str = ""
    targets: List[str] = []
    expected_hrv_impact: Literal["increase", "neutral", "variable"] = "neutral"
    expected_sleep_onset_impact: Literal["faster", "neutral", "variable"] = "neutral"


class ExploreRecommendation(BaseModel):
    """A ranked session recommendation with score + reasons"""
    session: ExploreSessionResponse
    recommendation_score: float = Field(ge=0.0, le=1.0)
    recommendation_reasons: List[str] = []
    expected_impact: Dict[str, Any] = {}


class ExploreRecommendRequest(BaseModel):
    user_id: str
    category: Literal["meditate", "breathe", "sleep", "learn", "all"] = "all"
    max_duration_minutes: int = Field(default=30, ge=1, le=60)
    time_of_day: Literal["morning", "afternoon", "evening", "night"] = "evening"
    intent_filter: Optional[str] = None  # awaken, focus, relax, reset, unwind_for_sleep


class SessionFeedbackRequest(BaseModel):
    user_id: str
    session_id: str
    completed: bool = True
    rating: Optional[int] = Field(default=None, ge=1, le=5)
    pre_hrv_rmssd: Optional[float] = None
    post_hrv_rmssd: Optional[float] = None
    pre_stress_score: Optional[float] = None
    post_stress_score: Optional[float] = None


class SessionFeedbackResponse(BaseModel):
    session_id: str
    session_title: str
    completed: bool
    observed_impact: Optional[Dict[str, Any]] = None
    expected_impact: Optional[Dict[str, Any]] = None
    outcome_matched_expectation: Optional[bool] = None
    message: str = "Logged"
