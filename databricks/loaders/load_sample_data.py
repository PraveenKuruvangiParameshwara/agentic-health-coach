"""
MyOura - Databricks Sample Data Loader
Generates and loads realistic health data for 10 test users
"""
import uuid
import random
import math
from datetime import datetime, date, timedelta
from typing import List, Dict, Any
import pandas as pd
from loguru import logger

# ─────────────────────────────────────────────
# SYNTHETIC DATA GENERATOR
# ─────────────────────────────────────────────

def generate_user_profiles() -> List[Dict]:
    """Generate 10 realistic user profiles"""
    profiles = [
        {
            "user_id": "user_001",
            "date_of_birth": "1990-03-15",
            "sex": "female",
            "height_cm": 165.0,
            "weight_kg": 62.0,
            "primary_goal": "sleep_quality",
            "secondary_goals": ["stress_reduction", "heart_health"],
            "chronotype": "evening",
            "health_conditions": [],
            "medications": [],
            "timezone": "America/New_York",
        },
        {
            "user_id": "user_002",
            "date_of_birth": "1985-07-22",
            "sex": "male",
            "height_cm": 180.0,
            "weight_kg": 82.0,
            "primary_goal": "fitness",
            "secondary_goals": ["longevity", "metabolic_health"],
            "chronotype": "morning",
            "health_conditions": [],
            "medications": [],
            "timezone": "America/Chicago",
        },
        {
            "user_id": "user_003",
            "date_of_birth": "1995-11-08",
            "sex": "female",
            "height_cm": 168.0,
            "weight_kg": 58.0,
            "primary_goal": "stress_reduction",
            "secondary_goals": ["sleep_quality", "womens_health"],
            "chronotype": "intermediate",
            "health_conditions": ["anxiety"],
            "medications": [],
            "timezone": "America/Los_Angeles",
        },
        {
            "user_id": "user_004",
            "date_of_birth": "1978-04-30",
            "sex": "male",
            "height_cm": 175.0,
            "weight_kg": 88.0,
            "primary_goal": "heart_health",
            "secondary_goals": ["weight_management", "metabolic_health"],
            "chronotype": "morning",
            "health_conditions": ["hypertension"],
            "medications": ["lisinopril"],
            "timezone": "America/New_York",
        },
        {
            "user_id": "user_005",
            "date_of_birth": "2000-01-12",
            "sex": "female",
            "height_cm": 162.0,
            "weight_kg": 55.0,
            "primary_goal": "womens_health",
            "secondary_goals": ["sleep_quality", "fitness"],
            "chronotype": "evening",
            "health_conditions": [],
            "medications": [],
            "timezone": "Europe/London",
        },
    ]
    return profiles


def generate_sleep_records(user_id: str, days: int = 90) -> List[Dict]:
    """Generate realistic sleep data with natural variation"""
    records = []
    base_sleep = random.uniform(6.5, 8.0)  # base hours for this user

    for i in range(days):
        record_date = date.today() - timedelta(days=days - i)

        # Add weekly pattern (worse on weekdays)
        weekday_penalty = 0.5 if record_date.weekday() < 5 else 0
        # Add random variation
        noise = random.gauss(0, 0.4)
        total_hours = max(4.0, min(10.0, base_sleep - weekday_penalty + noise))
        total_minutes = total_hours * 60

        # Sleep stages (realistic distribution)
        awake_pct = random.uniform(0.05, 0.15)
        deep_pct = random.uniform(0.12, 0.25)
        rem_pct = random.uniform(0.18, 0.28)
        light_pct = 1 - awake_pct - deep_pct - rem_pct

        sleep_score = int(
            60 +
            (total_hours - 6) * 8 +
            deep_pct * 40 +
            rem_pct * 30 +
            random.gauss(0, 5)
        )
        sleep_score = max(0, min(100, sleep_score))

        bedtime_hour = random.gauss(23, 0.5)
        start_dt = datetime.combine(record_date, datetime.min.time()).replace(
            hour=int(bedtime_hour) % 24,
            minute=random.randint(0, 59)
        )
        end_dt = start_dt + timedelta(hours=total_hours + random.uniform(0.3, 0.8))

        records.append({
            "record_id": str(uuid.uuid4()),
            "user_id": user_id,
            "date": record_date.isoformat(),
            "start_time": start_dt.isoformat(),
            "end_time": end_dt.isoformat(),
            "total_duration_minutes": round((end_dt - start_dt).total_seconds() / 60, 1),
            "time_asleep_minutes": round(total_minutes, 1),
            "sleep_score": sleep_score,
            "awake_minutes": round(total_minutes * awake_pct, 1),
            "rem_minutes": round(total_minutes * rem_pct, 1),
            "light_minutes": round(total_minutes * light_pct, 1),
            "deep_minutes": round(total_minutes * deep_pct, 1),
            "sleep_efficiency": round(1 - awake_pct, 3),
            "respiratory_rate": round(random.gauss(14.5, 1.0), 1),
            "avg_heart_rate": round(random.gauss(58, 4), 0),
            "lowest_heart_rate": round(random.gauss(50, 4), 0),
            "hrv_avg": round(random.gauss(45, 15), 1),
            "temperature_delta": round(random.gauss(0, 0.2), 2),
            "restfulness": round(random.uniform(70, 95), 1),
            "latency_minutes": round(random.gauss(12, 5), 1),
        })
    return records


def generate_hrv_records(user_id: str, days: int = 90) -> List[Dict]:
    """Generate HRV data with realistic trends"""
    records = []
    base_hrv = random.uniform(35, 75)

    for i in range(days):
        record_date = date.today() - timedelta(days=days - i)
        # HRV trends down with high activity, up with rest
        trend_factor = math.sin(i / 14) * 5  # 14-day cycle
        hrv = max(15, base_hrv + trend_factor + random.gauss(0, 5))

        records.append({
            "record_id": str(uuid.uuid4()),
            "user_id": user_id,
            "date": record_date.isoformat(),
            "hrv_rmssd": round(hrv, 1),
            "hrv_sdnn": round(hrv * 1.3, 1),
            "measurement_type": "nighttime",
            "baseline_7d": round(base_hrv + trend_factor, 1),
            "baseline_30d": round(base_hrv, 1),
            "trend": "stable" if abs(trend_factor) < 2 else ("improving" if trend_factor > 0 else "declining"),
        })
    return records


def generate_activity_records(user_id: str, days: int = 90) -> List[Dict]:
    """Generate daily activity data"""
    records = []
    base_steps = random.randint(6000, 12000)

    for i in range(days):
        record_date = date.today() - timedelta(days=days - i)
        # Less activity on weekends for office workers
        weekend_boost = 2000 if record_date.weekday() >= 5 else 0
        steps = max(500, int(base_steps + weekend_boost + random.gauss(0, 1500)))
        active_cal = steps * 0.04 + random.gauss(0, 20)
        bmr = random.uniform(1500, 2000)

        records.append({
            "record_id": str(uuid.uuid4()),
            "user_id": user_id,
            "date": record_date.isoformat(),
            "steps": steps,
            "active_calories": round(max(0, active_cal), 1),
            "total_calories": round(max(0, active_cal) + bmr, 1),
            "bmr_calories": round(bmr, 1),
            "activity_score": min(100, int(steps / 100)),
            "sedentary_hours": round(random.uniform(6, 12), 1),
            "low_activity_hours": round(random.uniform(2, 5), 1),
            "medium_activity_hours": round(random.uniform(1, 3), 1),
            "high_activity_hours": round(random.uniform(0, 1.5), 1),
            "met_minutes": round(steps * 0.01, 1),
        })
    return records


def generate_readiness_records(user_id: str, days: int = 90) -> List[Dict]:
    """Generate readiness scores"""
    records = []
    for i in range(days):
        record_date = date.today() - timedelta(days=days - i)
        base = random.gauss(75, 12)
        records.append({
            "record_id": str(uuid.uuid4()),
            "user_id": user_id,
            "date": record_date.isoformat(),
            "readiness_score": max(0, min(100, int(base))),
            "hrv_balance": round(random.gauss(0, 15), 1),
            "recovery_index": round(random.uniform(60, 100), 1),
            "resting_heart_rate": round(random.gauss(58, 6), 0),
            "body_temperature": round(random.gauss(36.6, 0.3), 1),
            "temperature_deviation": round(random.gauss(0, 0.2), 2),
            "previous_day_activity": round(random.uniform(40, 100), 1),
            "sleep_balance": round(random.gauss(70, 15), 1),
        })
    return records


def generate_stress_records(user_id: str, days: int = 90) -> List[Dict]:
    """Generate stress and mindfulness data"""
    records = []
    for i in range(days):
        record_date = date.today() - timedelta(days=days - i)
        # Stress higher on weekdays
        base_stress = 55 if record_date.weekday() < 5 else 30
        stress = max(0, min(100, int(base_stress + random.gauss(0, 15))))
        records.append({
            "record_id": str(uuid.uuid4()),
            "user_id": user_id,
            "date": record_date.isoformat(),
            "stress_score": stress,
            "mindful_minutes": round(max(0, random.gauss(10, 8)), 1),
            "recovery_score": round(random.uniform(50, 100), 1),
            "resilience_score": round(random.uniform(50, 100), 1),
            "daytime_stress_level": "high" if stress > 65 else "moderate" if stress > 40 else "low",
        })
    return records


# ─────────────────────────────────────────────
# MAIN LOADER
# ─────────────────────────────────────────────

def load_all_sample_data():
    """Load all sample data. In production, uses Databricks connector."""
    logger.info("🚀 Starting MyOura sample data load...")

    profiles = generate_user_profiles()
    logger.info(f"✅ Generated {len(profiles)} user profiles")

    all_data = {
        "user_profiles": profiles,
        "sleep_records": [],
        "hrv_records": [],
        "activity_records": [],
        "readiness_records": [],
        "stress_records": [],
    }

    for profile in profiles:
        uid = profile["user_id"]
        all_data["sleep_records"].extend(generate_sleep_records(uid, 90))
        all_data["hrv_records"].extend(generate_hrv_records(uid, 90))
        all_data["activity_records"].extend(generate_activity_records(uid, 90))
        all_data["readiness_records"].extend(generate_readiness_records(uid, 90))
        all_data["stress_records"].extend(generate_stress_records(uid, 90))
        logger.info(f"  ✅ Generated 90 days of data for {uid}")

    # Save as parquet files for Databricks COPY INTO
    import os
    os.makedirs("./data/sample", exist_ok=True)
    for table_name, records in all_data.items():
        df = pd.DataFrame(records)
        path = f"./data/sample/{table_name}.parquet"
        df.to_parquet(path, index=False)
        logger.info(f"  💾 Saved {len(records)} records → {path}")

    logger.info("✅ All sample data generated successfully!")
    logger.info("📋 To load into Databricks, run:")
    logger.info("   COPY INTO myoura.health_data.<table> FROM '/path/to/sample/*.parquet' FILEFORMAT = PARQUET")

    return all_data


if __name__ == "__main__":
    load_all_sample_data()
