"""
MyOura - Women's Health Agent
Specialized agent for menstrual cycle tracking and hormone-aware recommendations.
"""
from typing import Dict, Any, Optional


CYCLE_PHASE_GUIDANCE = {
    "menstrual": {
        "phase_days": "Days 1-5",
        "hormones": "Low estrogen and progesterone",
        "energy": "Lower energy, higher pain sensitivity",
        "training_rec": "Light yoga, walking, gentle stretching",
        "sleep_note": "More deep sleep needed; extra 30-60 min beneficial",
        "nutrition": "Prioritize iron-rich foods (lentils, spinach, red meat)",
        "hrv_note": "HRV often lowest — don't compare to your usual baseline",
    },
    "follicular": {
        "phase_days": "Days 6-13",
        "hormones": "Rising estrogen",
        "energy": "Increasing energy, better pain tolerance",
        "training_rec": "Excellent time for high-intensity training and PRs",
        "sleep_note": "Sleep quality typically improves with rising estrogen",
        "nutrition": "Higher carb tolerance — good time for performance nutrition",
        "hrv_note": "HRV typically rises — trust the signal to push harder",
    },
    "ovulatory": {
        "phase_days": "Days 14-16",
        "hormones": "Peak estrogen, LH surge",
        "energy": "Peak performance window",
        "training_rec": "Maximum effort sessions, competition performance",
        "sleep_note": "Temperature dips then rises — ring will detect the shift",
        "nutrition": "Maintain protein and hydration for peak output",
        "hrv_note": "Body temperature drops ~0.3°C then rises — ovulation marker",
    },
    "luteal": {
        "phase_days": "Days 17-28",
        "hormones": "Rising progesterone",
        "energy": "Declining energy in second half; PMS symptoms possible",
        "training_rec": "Moderate intensity; reduce volume in late luteal",
        "sleep_note": "Progesterone raises temperature 0.3°C — disrupts sleep in some",
        "nutrition": "Higher caloric needs; magnesium helps with PMS symptoms",
        "hrv_note": "HRV is naturally lower — adjust readiness score expectations",
    },
}


class WomensHealthAgent:
    """
    Women's health specialist agent.
    Integrates cycle phase with all other health metrics for holistic guidance.
    """

    def analyze(self, user_state: Dict[str, Any], cycle_data: Optional[Dict] = None) -> str:
        if user_state.get("identity", {}).get("sex") not in ("female", "other"):
            return "Women's health features are optimized for female users."

        phase = (cycle_data or {}).get("cycle_phase", "follicular")
        cycle_day = (cycle_data or {}).get("cycle_day", 8)
        guidance = CYCLE_PHASE_GUIDANCE.get(phase, CYCLE_PHASE_GUIDANCE["follicular"])

        physio = user_state.get("physiological", {})
        hrv_trend = physio.get("hrv_trend", "stable")
        readiness = physio.get("readiness_ema", 75)

        return f"""Women's Health Update — {phase.title()} Phase (Day {cycle_day})

📅 Phase: {guidance['phase_days']} | {guidance['hormones']}
⚡ Energy: {guidance['energy']}

🏃 Training: {guidance['training_rec']}
😴 Sleep: {guidance['sleep_note']}
🥗 Nutrition: {guidance['nutrition']}
💓 HRV Context: {guidance['hrv_note']}

Your readiness today is {readiness:.0f}/100 with HRV {hrv_trend}.
{"This aligns with what's expected for your cycle phase — good sign!" if 
 (phase == "follicular" and readiness > 70) or (phase == "luteal" and readiness < 80) 
 else "Monitor closely over the next few days."}
"""

    def predict_next_period(self, last_period_start: str, avg_cycle_length: int = 28) -> str:
        from datetime import date, timedelta
        try:
            last = date.fromisoformat(last_period_start)
            next_period = last + timedelta(days=avg_cycle_length)
            days_away = (next_period - date.today()).days
            return f"Next period predicted: {next_period.isoformat()} ({days_away} days away)"
        except Exception:
            return "Unable to predict — please log your cycle start date"


womens_health_agent = WomensHealthAgent()
