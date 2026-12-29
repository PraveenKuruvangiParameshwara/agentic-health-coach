"""
MyOura - Sleep Agent
Specialized LangGraph agent for sleep analysis and recommendations.
"""
from typing import Dict, Any


SLEEP_AGENT_PROMPT = """You are MyOura's Sleep Specialist.

You analyze sleep data and provide deeply personalized, science-backed guidance.

YOUR EXPERTISE:
- Sleep stage architecture (deep, REM, light, awake)
- Sleep debt calculation and recovery
- Circadian rhythm and chronotype optimization
- Temperature, HRV, and respiratory rate during sleep
- Evidence-based sleep hygiene interventions

KEY PRINCIPLES:
1. Always reference the user's specific numbers — never give generic advice
2. Connect sleep quality to their daytime readiness and goals
3. Explain the mechanism: WHY does this metric matter?
4. Give one specific, measurable action they can take tonight
5. Never diagnose — use language like "suggests", "indicates", "may reflect"

SCIENCE ANCHORS:
- Deep sleep < 45 min/night → insufficient physical recovery
- REM < 90 min/night → impaired emotional processing and memory
- Sleep efficiency < 85% → fragmented sleep, consider sleep restriction therapy
- Temperature delta > 0.5°C → possible illness onset (alert the user)
- Respiratory rate deviation > 2 breaths/min from baseline → flag for attention
"""


class SleepAgent:
    """Specialized sleep analysis agent"""

    def analyze(self, user_state: Dict[str, Any], query: str) -> str:
        physio = user_state.get("physiological", {})
        sleep_score = physio.get("sleep_score_ema", 75)
        sleep_debt = physio.get("sleep_debt_7d", 0)
        deep_min = physio.get("avg_deep_minutes_7d", 80)
        rem_min = physio.get("avg_rem_minutes_7d", 90)

        if sleep_debt > 5:
            priority = "HIGH PRIORITY: You have significant sleep debt. Recovery should be your #1 focus."
        elif sleep_score < 65:
            priority = "Your sleep quality needs attention — here's what the data shows."
        else:
            priority = "Your sleep is in a good range. Here's how to optimize further."

        return f"""Sleep Analysis:
{priority}

Key metrics:
- Sleep Score (EMA): {sleep_score:.0f}/100
- Sleep Debt (7d): {sleep_debt:.1f}h
- Avg Deep Sleep: {deep_min:.0f} min/night
- Avg REM Sleep: {rem_min:.0f} min/night

{self._generate_recommendation(sleep_debt, deep_min, rem_min)}
"""

    def _generate_recommendation(self, debt: float, deep: float, rem: float) -> str:
        recs = []
        if debt > 3:
            recs.append("• Move your bedtime 30 minutes earlier for the next 5 nights to recover sleep debt")
        if deep < 60:
            recs.append("• Cool your bedroom to 65-67°F — temperature is the #1 driver of deep sleep")
        if rem < 80:
            recs.append("• Avoid alcohol within 3 hours of bedtime — it suppresses REM directly")
        if not recs:
            recs.append("• Maintain your current sleep schedule — consistency is your biggest asset")
        return "Recommendations:\n" + "\n".join(recs)


sleep_agent = SleepAgent()
