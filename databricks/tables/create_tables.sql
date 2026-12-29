-- ============================================================
-- MyOura - Databricks Table Definitions
-- Catalog: myoura | Schema: health_data
-- ============================================================

-- Create catalog and schema
CREATE CATALOG IF NOT EXISTS myoura;
USE CATALOG myoura;
CREATE SCHEMA IF NOT EXISTS health_data;
USE SCHEMA health_data;

-- ─────────────────────────────────────────────
-- 1. USER PROFILES
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id         STRING NOT NULL,
    date_of_birth   DATE,
    sex             STRING,              -- male, female, other
    height_cm       DOUBLE,
    weight_kg       DOUBLE,
    primary_goal    STRING,              -- sleep_quality, fitness, etc.
    secondary_goals ARRAY<STRING>,
    chronotype      STRING,              -- morning, evening, intermediate
    health_conditions ARRAY<STRING>,
    medications     ARRAY<STRING>,
    timezone        STRING DEFAULT 'UTC',
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_user_profiles PRIMARY KEY (user_id)
)
USING DELTA
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 2. SLEEP RECORDS
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sleep_records (
    record_id               STRING NOT NULL,
    user_id                 STRING NOT NULL,
    date                    DATE NOT NULL,
    start_time              TIMESTAMP,
    end_time                TIMESTAMP,
    total_duration_minutes  DOUBLE,
    time_asleep_minutes     DOUBLE,
    sleep_score             INT,         -- 0–100
    awake_minutes           DOUBLE DEFAULT 0,
    rem_minutes             DOUBLE DEFAULT 0,
    light_minutes           DOUBLE DEFAULT 0,
    deep_minutes            DOUBLE DEFAULT 0,
    sleep_efficiency        DOUBLE,      -- 0.0–1.0
    respiratory_rate        DOUBLE,      -- breaths/min
    avg_heart_rate          DOUBLE,
    lowest_heart_rate       DOUBLE,
    hrv_avg                 DOUBLE,
    temperature_delta       DOUBLE,      -- deviation from baseline °C
    restfulness             DOUBLE,
    latency_minutes         DOUBLE,
    created_at              TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_sleep PRIMARY KEY (record_id)
)
USING DELTA
PARTITIONED BY (date)
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 3. HEART RATE RECORDS (time-series)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS heart_rate_records (
    record_id   STRING NOT NULL,
    user_id     STRING NOT NULL,
    timestamp   TIMESTAMP NOT NULL,
    bpm         INT,
    source      STRING DEFAULT 'ring',  -- ring, manual, apple_health
    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_hr PRIMARY KEY (record_id)
)
USING DELTA
PARTITIONED BY (date(timestamp))
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 4. HRV RECORDS
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS hrv_records (
    record_id           STRING NOT NULL,
    user_id             STRING NOT NULL,
    date                DATE NOT NULL,
    hrv_rmssd           DOUBLE,         -- ms — primary HRV metric
    hrv_sdnn            DOUBLE,         -- ms — standard deviation
    measurement_type    STRING DEFAULT 'nighttime',
    baseline_7d         DOUBLE,
    baseline_30d        DOUBLE,
    trend               STRING,         -- improving, declining, stable
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_hrv PRIMARY KEY (record_id)
)
USING DELTA
PARTITIONED BY (date)
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 5. ACTIVITY RECORDS
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS activity_records (
    record_id               STRING NOT NULL,
    user_id                 STRING NOT NULL,
    date                    DATE NOT NULL,
    steps                   INT DEFAULT 0,
    active_calories         DOUBLE DEFAULT 0,
    total_calories          DOUBLE DEFAULT 0,
    bmr_calories            DOUBLE DEFAULT 0,
    activity_score          INT,        -- 0–100
    sedentary_hours         DOUBLE DEFAULT 0,
    low_activity_hours      DOUBLE DEFAULT 0,
    medium_activity_hours   DOUBLE DEFAULT 0,
    high_activity_hours     DOUBLE DEFAULT 0,
    met_minutes             DOUBLE,
    created_at              TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_activity PRIMARY KEY (record_id)
)
USING DELTA
PARTITIONED BY (date)
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 6. WORKOUT RECORDS
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS workout_records (
    record_id           STRING NOT NULL,
    user_id             STRING NOT NULL,
    date                DATE NOT NULL,
    start_time          TIMESTAMP,
    end_time            TIMESTAMP,
    workout_type        STRING,
    duration_minutes    DOUBLE,
    active_calories     DOUBLE,
    distance_km         DOUBLE,
    avg_heart_rate      DOUBLE,
    max_heart_rate      DOUBLE,
    source              STRING DEFAULT 'manual',
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_workout PRIMARY KEY (record_id)
)
USING DELTA
PARTITIONED BY (date)
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 7. READINESS RECORDS
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS readiness_records (
    record_id                   STRING NOT NULL,
    user_id                     STRING NOT NULL,
    date                        DATE NOT NULL,
    readiness_score             INT,        -- 0–100
    hrv_balance                 DOUBLE,
    recovery_index              DOUBLE,
    resting_heart_rate          DOUBLE,
    body_temperature            DOUBLE,
    temperature_deviation       DOUBLE,
    previous_day_activity       DOUBLE,
    sleep_balance               DOUBLE,
    created_at                  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_readiness PRIMARY KEY (record_id)
)
USING DELTA
PARTITIONED BY (date)
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 8. BIOMETRICS RECORDS
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS biometrics_records (
    record_id               STRING NOT NULL,
    user_id                 STRING NOT NULL,
    date                    DATE NOT NULL,
    weight_kg               DOUBLE,
    body_fat_percentage     DOUBLE,
    bmi                     DOUBLE,
    blood_oxygen_spo2       DOUBLE,         -- %
    respiratory_rate        DOUBLE,         -- breaths/min
    skin_temperature        DOUBLE,         -- celsius
    core_temperature        DOUBLE,
    created_at              TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_biometrics PRIMARY KEY (record_id)
)
USING DELTA
PARTITIONED BY (date)
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 9. STRESS RECORDS
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS stress_records (
    record_id           STRING NOT NULL,
    user_id             STRING NOT NULL,
    date                DATE NOT NULL,
    stress_score        INT,            -- 0–100 (higher = more stress)
    mindful_minutes     DOUBLE DEFAULT 0,
    recovery_score      DOUBLE,
    resilience_score    DOUBLE,
    daytime_stress_level STRING,        -- low, moderate, high
    created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_stress PRIMARY KEY (record_id)
)
USING DELTA
PARTITIONED BY (date)
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 10. WOMENS HEALTH RECORDS
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS cycle_records (
    record_id               STRING NOT NULL,
    user_id                 STRING NOT NULL,
    date                    DATE NOT NULL,
    cycle_day               INT,
    cycle_phase             STRING,     -- menstrual, follicular, ovulatory, luteal
    temperature_deviation   DOUBLE,
    predicted_period_start  DATE,
    created_at              TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT pk_cycle PRIMARY KEY (record_id)
)
USING DELTA
PARTITIONED BY (date)
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 11. HEALTH INSIGHTS (AI-generated)
-- ─────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS health_insights (
    insight_id          STRING NOT NULL,
    user_id             STRING NOT NULL,
    category            STRING,
    title               STRING,
    summary             STRING,
    detailed_explanation STRING,
    recommendations     ARRAY<STRING>,
    severity            STRING,         -- thriving, good, needs_attention, concerning
    confidence_score    DOUBLE,
    llm_model           STRING,
    generated_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    user_feedback       INT,            -- -1 negative, 0 neutral, 1 positive
    CONSTRAINT pk_insight PRIMARY KEY (insight_id)
)
USING DELTA
PARTITIONED BY (date(generated_at))
TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true');

-- ─────────────────────────────────────────────
-- 12. USER STATE (materialized view for personalization engine)
-- ─────────────────────────────────────────────
CREATE OR REPLACE VIEW user_state_view AS
SELECT
    u.user_id,
    u.sex,
    u.date_of_birth,
    DATEDIFF(CURRENT_DATE, u.date_of_birth) / 365 AS age,
    u.height_cm,
    u.weight_kg,
    u.primary_goal,
    u.secondary_goals,
    u.chronotype,
    u.health_conditions,
    -- 7-day sleep averages
    s7.avg_sleep_score_7d,
    s7.avg_sleep_duration_7d,
    s7.avg_deep_minutes_7d,
    s7.avg_rem_minutes_7d,
    -- HRV baselines
    h30.hrv_baseline_30d,
    h7.hrv_trend_7d,
    -- Activity averages
    a7.avg_steps_7d,
    a7.avg_active_calories_7d,
    a7.workout_count_7d,
    -- Readiness
    r7.avg_readiness_7d,
    -- Stress
    st7.avg_stress_7d,
    st7.total_mindful_minutes_7d
FROM user_profiles u
LEFT JOIN (
    SELECT user_id,
        AVG(sleep_score) AS avg_sleep_score_7d,
        AVG(time_asleep_minutes/60) AS avg_sleep_duration_7d,
        AVG(deep_minutes) AS avg_deep_minutes_7d,
        AVG(rem_minutes) AS avg_rem_minutes_7d
    FROM sleep_records
    WHERE date >= CURRENT_DATE - INTERVAL 7 DAYS
    GROUP BY user_id
) s7 ON u.user_id = s7.user_id
LEFT JOIN (
    SELECT user_id, AVG(hrv_rmssd) AS hrv_baseline_30d
    FROM hrv_records
    WHERE date >= CURRENT_DATE - INTERVAL 30 DAYS
    GROUP BY user_id
) h30 ON u.user_id = h30.user_id
LEFT JOIN (
    SELECT user_id,
        CASE
            WHEN AVG(hrv_rmssd) > LAG(AVG(hrv_rmssd)) OVER (PARTITION BY user_id ORDER BY MAX(date))
            THEN 'improving'
            WHEN AVG(hrv_rmssd) < LAG(AVG(hrv_rmssd)) OVER (PARTITION BY user_id ORDER BY MAX(date))
            THEN 'declining'
            ELSE 'stable'
        END AS hrv_trend_7d
    FROM hrv_records
    WHERE date >= CURRENT_DATE - INTERVAL 7 DAYS
    GROUP BY user_id
) h7 ON u.user_id = h7.user_id
LEFT JOIN (
    SELECT user_id,
        AVG(steps) AS avg_steps_7d,
        AVG(active_calories) AS avg_active_calories_7d,
        COUNT(*) AS workout_count_7d
    FROM activity_records
    WHERE date >= CURRENT_DATE - INTERVAL 7 DAYS
    GROUP BY user_id
) a7 ON u.user_id = a7.user_id
LEFT JOIN (
    SELECT user_id, AVG(readiness_score) AS avg_readiness_7d
    FROM readiness_records
    WHERE date >= CURRENT_DATE - INTERVAL 7 DAYS
    GROUP BY user_id
) r7 ON u.user_id = r7.user_id
LEFT JOIN (
    SELECT user_id,
        AVG(stress_score) AS avg_stress_7d,
        SUM(mindful_minutes) AS total_mindful_minutes_7d
    FROM stress_records
    WHERE date >= CURRENT_DATE - INTERVAL 7 DAYS
    GROUP BY user_id
) st7 ON u.user_id = st7.user_id;
