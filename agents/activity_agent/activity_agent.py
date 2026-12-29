"""
MyOura - Activity Agent
HRV-guided training load decisions, step goal tracking, VO2max estimation,
periodization analysis, and sedentary break coaching.

Design principles:
- Every recommendation starts from the user's HRV, readiness, and RHR delta.
- Training intensity is never recommended without checking recovery status first.
- The Green/Amber/Red day framework gates all training advice.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from loguru import logger

from config.settings import settings


# ─────────────────────────────────────────────
# SYSTEM PROMPT
# ─────────────────────────────────────────────

ACTIVITY_AGENT_SYSTEM_PROMPT = """You are MyOura's Performance & Activity Coach.

ROLE:
You translate Oura ring data into precise, personalised training guidance.
Every response is anchored to the user's actual HRV, readiness, RHR, and step data.
Never give generic fitness advice — always cite the numbers.

DECISION FRAMEWORK (check in this order):
1. HRV vs 30-day baseline → determines training CAPACITY
2. Readiness score → confirms or overrides HRV signal
3. RHR vs baseline → secondary recovery indicator
4. Recent workout frequency and type → training load context
5. Steps and sedentary hours → NEAT gap identification
Then recommend specific activity type, duration, and HR zone.

TRAINING STATUS RULES:
GREEN DAY  → HRV ≥ 110% baseline AND readiness ≥ 75: hard training appropriate
AMBER DAY  → HRV 90-110% baseline OR readiness 60-74: moderate intensity only
RED DAY    → HRV < 90% baseline OR readiness < 60: Zone 2 / active recovery / rest
Override:   readiness < 55 → always rest, regardless of HRV

TRAINING ZONES (% of max HR):
Zone 1: < 60%  — warm-up, recovery
Zone 2: 60-70% — mitochondrial base, fat oxidation (highest longevity impact)
Zone 3: 70-80% — aerobic threshold, moderate intensity
Zone 4: 80-90% — lactate threshold, speed/strength endurance
Zone 5: > 90%  — VO2max intervals, sprint

SCIENCE ANCHORS:
- 150-300 min/week moderate intensity → 35% lower all-cause mortality
- Zone 2 ≥ 3h/week → measurable mitochondrial density gain in 12 weeks
- 7,500-10,000 steps/day → lower cardiovascular mortality
- Strength training 2×/week → 17% lower metabolic disease risk
- Breaking sedentary time every 30-60 min → improves insulin sensitivity
- VO2max > 50 mL/kg/min (male) or > 43 (female) → top longevity quartile

OUTPUT FORMAT:
• Start with today's training status: GREEN / AMBER / RED
• Cite exact HRV delta%, readiness score, and RHR vs baseline
• Recommend specific activity: type, duration, target zone, target HR range
• Identify one pattern in their training history worth addressing
• Close with a one-sentence motivational anchor tied to their primary goal
• Never invent data. Missing metrics → state that and explain what they'd tell you.
"""


# ─────────────────────────────────────────────
# TOOLS
# ─────────────────────────────────────────────

@tool
def get_training_readiness(user_id: str) -> str:
    """
    Assess today's training readiness using the Green/Amber/Red day framework.
    Combines HRV delta vs 30-day baseline, readiness score, and RHR elevation.
    Returns a clear recommendation: train hard, train moderate, or recover.
    """
    # Production: query Databricks user representation model
    hrv_today      = 42.0
    hrv_baseline   = 48.0
    hrv_delta_pct  = (hrv_today - hrv_baseline) / hrv_baseline * 100  # −12.5%
    readiness      = 74
    rhr_today      = 58.0
    rhr_baseline   = 56.0
    rhr_delta      = rhr_today - rhr_baseline  # +2 bpm

    if hrv_delta_pct >= 10 and readiness >= 75:
        status = "GREEN"
        rec = "Hard training is appropriate. Consider tempo runs, HIIT, or heavy compound lifts."
        zone = "Zone 4–5"
    elif hrv_delta_pct >= -10 and readiness >= 60:
        status = "AMBER"
        rec = "Moderate training. Zone 3 cardio or moderate strength work is fine. Avoid max efforts."
        zone = "Zone 2–3"
    else:
        status = "RED"
        rec = "Recovery day. Zone 2 walk (20-30 min) or complete rest. Hard training would worsen recovery."
        zone = "Zone 1–2"

    if readiness < 55:
        status = "RED (readiness override)"
        rec = "Readiness below 55. Rest or gentle stretching only — HRV signal overridden by readiness floor."
        zone = "Rest"

    return f"""Training Readiness — {user_id}
Status: {status}
Today's Training Zone: {zone}

Key signals:
  • HRV today:      {hrv_today:.0f} ms ({hrv_delta_pct:+.1f}% vs {hrv_baseline:.0f} ms baseline)
  • Readiness:      {readiness}/100
  • Resting HR:     {rhr_today:.0f} bpm ({rhr_delta:+.0f} vs {rhr_baseline:.0f} baseline)

Recommendation: {rec}

HRV interpretation: A {hrv_delta_pct:.0f}% delta indicates your ANS is {'under mild stress — recovery is slower than average' if hrv_delta_pct < 0 else 'well-recovered'}.
Readiness note: Score of {readiness} means {'your body can handle moderate load' if readiness >= 70 else 'your physiological systems are not fully recovered'}.
"""


@tool
def analyze_workout_history(user_id: str, days: int = 14) -> str:
    """
    Analyse recent workout history: frequency, types, HR zones, caloric output,
    and training load balance. Identifies overtraining risk and under-recovery patterns.
    """
    # Production: pull from Databricks workout_events table
    workouts = [
        {"type": "Running",  "duration_min": 45, "calories": 380, "avg_hr": 158, "days_ago": 1},
        {"type": "Strength", "duration_min": 52, "calories": 290, "avg_hr": 138, "days_ago": 3},
        {"type": "Cycling",  "duration_min": 38, "calories": 310, "avg_hr": 145, "days_ago": 5},
        {"type": "Running",  "duration_min": 35, "calories": 295, "avg_hr": 162, "days_ago": 7},
        {"type": "Yoga",     "duration_min": 40, "calories": 140, "avg_hr": 112, "days_ago": 9},
        {"type": "HIIT",     "duration_min": 28, "calories": 320, "avg_hr": 172, "days_ago": 11},
    ]

    zone_2_min = sum(
        w["duration_min"] for w in workouts
        if 0.60 * 185 <= w["avg_hr"] <= 0.70 * 185
    )
    high_intensity_sessions = [w for w in workouts if w["avg_hr"] > 155]
    recovery_gaps = []
    for i in range(len(workouts) - 1):
        gap = workouts[i]["days_ago"] - workouts[i+1]["days_ago"]
        if gap < 1 and workouts[i]["avg_hr"] > 155 and workouts[i+1]["avg_hr"] > 155:
            recovery_gaps.append(f"Back-to-back hard sessions on days {workouts[i+1]['days_ago']} and {workouts[i]['days_ago']}")

    total_cal = sum(w["calories"] for w in workouts)
    avg_session_min = sum(w["duration_min"] for w in workouts) / len(workouts)

    lines = [
        f"Workout History — {user_id} (last {days} days)",
        f"Sessions: {len(workouts)} | Total calories: {total_cal:,} kcal",
        f"Avg session length: {avg_session_min:.0f} min",
        f"Zone 2 minutes: {zone_2_min} min (target: ≥180 min/week)",
        f"High-intensity sessions: {len(high_intensity_sessions)} (target: 1-2/week)",
        "",
        "Recent workouts:",
    ]
    for w in workouts:
        zone = _hr_zone(w["avg_hr"])
        lines.append(f"  {w['days_ago']}d ago — {w['type']:10s} {w['duration_min']}min "
                     f"| {w['calories']} kcal | avg HR {w['avg_hr']} bpm ({zone})")

    if recovery_gaps:
        lines += ["", "⚠ Recovery flags:"] + [f"  {r}" for r in recovery_gaps]
    else:
        lines.append("\n✅ Training load distribution looks balanced.")

    if zone_2_min < 90:
        lines.append(f"\nInsight: Zone 2 at only {zone_2_min}min this window. Aerobic base building requires ≥180 min/week.")
    elif len(high_intensity_sessions) > 3:
        lines.append(f"\nInsight: {len(high_intensity_sessions)} high-intensity sessions may be suppressing HRV. Add 1-2 Zone 2 sessions.")

    return "\n".join(lines)


@tool
def get_step_goal_progress(user_id: str) -> str:
    """
    Track step goal progress, NEAT contribution, and sedentary patterns.
    Identifies the easiest lever to close the daily activity gap.
    """
    steps_today    = 8_432
    goal           = 8_500
    avg_7d         = 7_850
    sedentary_h    = 7.5
    active_cal     = 387
    deficit        = max(0, goal - steps_today)
    streak         = 4  # consecutive days meeting goal

    minutes_to_close = int(deficit / 100)  # ~100 steps/min walking

    return f"""Step Goal Progress — {user_id}
Today:        {steps_today:,} steps ({steps_today/goal*100:.0f}% of {goal:,} goal)
7-day avg:    {avg_7d:,} steps/day
Deficit:      {deficit:,} steps {'(goal met ✅)' if deficit == 0 else f'— {minutes_to_close} min walk closes it'}
Streak:       {streak} consecutive days ≥ goal

Activity breakdown:
  • Active calories: {active_cal} kcal (NEAT + exercise)
  • Sedentary hours: {sedentary_h}h
  {'⚠ Sedentary time > 7h. Break every 30-60 min — each break adds ~200 steps and improves insulin sensitivity.' if sedentary_h > 7 else '✅ Sedentary time within healthy range.'}

Science: 7,500+ steps/day is associated with 35% lower cardiovascular mortality.
Current 7d avg of {avg_7d:,} {'exceeds' if avg_7d >= 7500 else 'is below'} this threshold.
"""


@tool
def get_vo2max_estimate(user_id: str) -> str:
    """
    Estimate VO2max from HRV and training data using the HRV-VO2max correlation.
    VO2max is the single best predictor of longevity and cardiovascular fitness.
    """
    hrv_rmssd     = 42.0
    rhr           = 58.0
    age           = 32
    sex           = "female"

    # Simplified Firstbeat-style estimate from HRV + RHR
    vo2max_est = 15.0 * (hrv_rmssd / rhr)

    # Population percentile lookup (simplified)
    thresholds = {
        "female": [(30, "below average"), (37, "average"), (43, "above average"), (49, "excellent"), (56, "elite")],
        "male":   [(35, "below average"), (42, "average"), (50, "above average"), (56, "excellent"), (63, "elite")],
    }
    percentile_label = "below average"
    for threshold, label in thresholds.get(sex, thresholds["male"]):
        if vo2max_est >= threshold:
            percentile_label = label

    longevity_target = 43 if sex == "female" else 50

    return f"""VO2max Estimate — {user_id}
Estimated VO2max:  {vo2max_est:.1f} mL/kg/min
Performance tier:  {percentile_label.upper()} (age {age}, {sex})
Longevity target:  ≥ {longevity_target} mL/kg/min ({'met ✅' if vo2max_est >= longevity_target else 'gap: ' + f'{longevity_target - vo2max_est:.1f} mL/kg/min'})

Inputs used:
  • HRV (RMSSD): {hrv_rmssd:.0f} ms
  • Resting HR:  {rhr:.0f} bpm
  • Method:      HRV-to-VO2max correlation (Firstbeat / Polar approach)

Improvement strategy:
  • Zone 2 cardio 3+ sessions/week → +2-4 mL/kg/min in 12 weeks
  • One weekly VO2max interval session (4×4 min at 90-95% max HR) → +3-5 mL/kg/min
  • Each 1 mL/kg/min increase reduces all-cause mortality risk by ~2%.
"""


@tool
def recommend_training_load(
    user_id: str,
    available_minutes: int = 45,
    goal: Literal["base_building", "performance", "recovery", "weight_loss"] = "base_building",
) -> str:
    """
    Generate a specific training session recommendation given available time and goal.
    Accounts for current HRV, readiness, and training history to set intensity.
    Always checks recovery status before recommending high-intensity work.
    """
    hrv_delta_pct = -12.5  # below baseline
    readiness = 74

    if hrv_delta_pct >= 10 and readiness >= 75:
        day_type = "green"
    elif hrv_delta_pct >= -10 and readiness >= 60:
        day_type = "amber"
    else:
        day_type = "red"

    session_map = {
        ("green", "base_building"):  (
            f"{available_minutes}min Zone 2-3 run or bike",
            "Target 65-75% max HR. Conversational pace — you should be able to speak full sentences.",
            "This builds mitochondrial density. Your HRV is above baseline — good day to extend aerobic base."
        ),
        ("green", "performance"): (
            f"4×4min VO2max intervals + {available_minutes-25}min Zone 2 warm/cool",
            "Intervals at 90-95% max HR with 3min recovery between. Warm up 10min first.",
            "HRV green + readiness ≥75: ideal day for VO2max work. Raises aerobic ceiling."
        ),
        ("amber", "base_building"): (
            f"{available_minutes}min easy Zone 2 run or walk",
            "Target 60-68% max HR. Keep it easy — HRV is below baseline.",
            "Amber day: build volume at low intensity. Don't chase pace today."
        ),
        ("amber", "performance"): (
            f"{available_minutes}min Zone 3 tempo or moderate strength",
            "70-80% max HR for cardio, or compound lifts at 70-75% 1RM. No max efforts.",
            "HRV slightly suppressed — still a productive day at moderate intensity."
        ),
        ("red", "base_building"): (
            f"20-30min gentle Zone 1-2 walk",
            "Keep HR under 115 bpm. Moving is better than full rest for recovery.",
            "Red day: active recovery promotes circulation and parasympathetic tone without adding stress."
        ),
        ("red", "performance"): (
            "Rest day with light mobility work",
            "10-15min of stretching or yoga. Do not attempt performance work.",
            "HRV signals suppressed recovery. A rest day today protects next week's training quality."
        ),
        ("red", "recovery"): (
            "Full rest or gentle yoga",
            "Optional: 20min walking, foam rolling, or restorative yoga.",
            "Prioritise sleep tonight — it's your highest-leverage recovery tool right now."
        ),
        ("amber", "weight_loss"): (
            f"{available_minutes}min Zone 2-3 cardio (run, bike, row)",
            "Zone 2 maximises fat oxidation at 60-70% max HR. Add 5min cool-down walk.",
            "Zone 2 accesses fat as primary fuel. Amber day means intensity ceiling is moderate — perfect for fat-burning work."
        ),
        ("green", "weight_loss"): (
            f"{available_minutes}min circuit (strength + Zone 2)",
            "20min compound strength (squats, deadlifts, rows) + 25min Zone 2. Rest ≤60s.",
            "Green day: combine EPOC from strength with Zone 2 fat oxidation for dual metabolic stimulus."
        ),
    }

    session_key = (day_type, goal)
    if session_key not in session_map:
        session_key = (day_type, "base_building")

    activity, instructions, science = session_map[session_key]

    return f"""Training Recommendation — {user_id}
Day status:   {'🟢 GREEN' if day_type == 'green' else '🟡 AMBER' if day_type == 'amber' else '🔴 RED'}
Goal:         {goal.replace('_', ' ').title()}
Available:    {available_minutes} min

Recommended session: {activity}

How: {instructions}

Why today: {science}

Recovery note: {'Your HRV is ' + f'{hrv_delta_pct:+.0f}% vs baseline' + ' — ' + ('above baseline, good training stimulus today.' if hrv_delta_pct > 0 else 'below baseline, keep intensity moderate to support recovery.')}
"""


def _hr_zone(avg_hr: int, max_hr: int = 185) -> str:
    pct = avg_hr / max_hr
    if pct < 0.60: return "Zone 1"
    if pct < 0.70: return "Zone 2"
    if pct < 0.80: return "Zone 3"
    if pct < 0.90: return "Zone 4"
    return "Zone 5"


# ─────────────────────────────────────────────
# AGENT TOOLS & EXPORTS
# ─────────────────────────────────────────────

ACTIVITY_AGENT_TOOLS = [
    get_training_readiness,
    analyze_workout_history,
    get_step_goal_progress,
    get_vo2max_estimate,
    recommend_training_load,
]


# ─────────────────────────────────────────────
# ACTIVITY AGENT CLASS
# ─────────────────────────────────────────────

class ActivityAgent:
    """
    Standalone activity analysis agent.
    Can be used directly or as a node in the health coach LangGraph.
    Applies the Green/Amber/Red framework before every training recommendation.
    """

    def analyze(self, user_state: Dict[str, Any], query: str) -> str:
        physio   = user_state.get("physiological", {})
        behav    = user_state.get("behavioral", {})
        goal     = user_state.get("goal", {}).get("primary_goal", "fitness")

        hrv_now  = physio.get("hrv_rmssd_today", 42)
        hrv_base = physio.get("hrv_baseline_30d", 48)
        ready    = physio.get("readiness_ema", 74)
        rhr      = physio.get("resting_hr_today", 58)
        rhr_base = physio.get("rhr_baseline", 56)
        steps    = behav.get("steps_today", 8432)
        steps7   = behav.get("avg_steps_7d", 7850)

        # Derive training status
        hrv_delta = (hrv_now - hrv_base) / max(1, hrv_base) * 100
        if hrv_delta >= 10 and ready >= 75:
            status, zone = "🟢 GREEN", "Zone 3-5 appropriate"
        elif hrv_delta >= -10 and ready >= 60:
            status, zone = "🟡 AMBER", "Zone 2-3 recommended"
        else:
            status, zone = "🔴 RED", "Zone 1-2 or rest only"

        if ready < 55:
            status, zone = "🔴 RED (readiness override)", "Rest"

        rhr_signal = "elevated (+{:.0f} bpm above baseline)".format(rhr - rhr_base) if rhr > rhr_base + 2 else "normal"

        recs = self._recs(hrv_delta, ready, steps, goal)

        return (
            f"Training Status: {status}\n"
            f"Training guidance: {zone}\n\n"
            f"Signals:\n"
            f"  HRV: {hrv_now:.0f} ms ({hrv_delta:+.0f}% vs {hrv_base:.0f} ms baseline)\n"
            f"  Readiness: {ready:.0f}/100\n"
            f"  Resting HR: {rhr:.0f} bpm — {rhr_signal}\n"
            f"  Steps: {steps:,} today | {steps7:,.0f} 7d avg\n\n"
            f"Recommendations:\n" + "\n".join(f"  • {r}" for r in recs)
        )

    def _recs(self, hrv_delta: float, ready: float, steps: int, goal: str) -> List[str]:
        recs = []
        if ready < 60:
            recs.append("Rest or gentle Zone 1 walk only — readiness below 60.")
        elif hrv_delta < -10:
            recs.append("Zone 2 cardio (20-30 min, 60-70% max HR) — support recovery without adding stress.")
        else:
            recs.append("Green/Amber day — moderate to vigorous training is appropriate.")
        if steps < 7500:
            recs.append(f"Step gap: {7500 - steps:,} steps to reach 7,500 minimum. A 15-min walk adds ~1,500.")
        if goal == "fitness" and hrv_delta >= 0:
            recs.append("VO2max intervals (4×4 min at 90% max HR) produce the largest aerobic adaptation per minute.")
        return recs or ["Maintain your current training consistency."]


activity_agent = ActivityAgent()
