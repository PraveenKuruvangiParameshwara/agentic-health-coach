"""
MyOura Conversational Bot
=========================
Orchestrator bot that surfaces all available MyOura agents in a terminal UI.

On launch:
  1. Greets the user by name and shows today's readiness snapshot
  2. Lists all agents at your service
  3. Routes to the selected specialist — injecting ground-truth health data
  4. Handles ML (sklearn) and DL (PyTorch) model questions inline
  5. Optional Qwen3Guard pre-flight safety screening on every message

Agents available:
  [1] 😴  Sleep & Recovery Specialist
  [2] 💓  HRV & Heart Health Analyst
  [3] 🏃  Activity & Movement Coach
  [4] 🧠  Stress & Mindfulness Guide
  [5] ⚡  Readiness & Vitals Dashboard
  [6] 🧘  Explore Sessions Guide
  [7] 🌸  Women's Health & Nutrition
  [8] 🤖  ML Predictions & Forecasting
  [9] 🧬  Deep Learning Insights
  [10] 💍  General Health Companion

Run:
  python -m bot.myoura_bot
  python -m bot.myoura_bot --user user_002
  python -m bot.myoura_bot --guardrail          # active blocking
  python -m bot.myoura_bot --shadow-guard       # log-only, no block
  python -m bot.myoura_bot --list-users         # show available user IDs
"""
import argparse
import os
import textwrap
from typing import Optional

from bot.guardrail import Qwen3GuardClient, apply_guardrail
from bot.health_data import (
    MOCK_USERS,
    get_mock_health_data,
    run_sleep_prediction,
    run_anomaly_detection,
    run_readiness_scoring,
    run_intervention_recommendations,
    run_hrv_forecast,
    run_sleep_stage_classification,
)


# ─────────────────────────────────────────────
# TERMINAL COLOUR HELPERS
# ─────────────────────────────────────────────

RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"
CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
RED     = "\033[91m"
BLUE    = "\033[94m"
MAGENTA = "\033[95m"
WHITE   = "\033[97m"


def c(text, colour):   return f"{colour}{text}{RESET}"
def header(text):      print(f"\n{BOLD}{CYAN}{'─'*64}{RESET}\n{BOLD}{WHITE}  {text}{RESET}\n{BOLD}{CYAN}{'─'*64}{RESET}")
def subheader(text):   print(f"\n{BOLD}{BLUE}  ▶  {text}{RESET}")
def bullet(text):      print(f"  {GREEN}•{RESET} {text}")
def info(text):        print(f"  {CYAN}ℹ  {text}{RESET}")
def warn(text):        print(f"  {YELLOW}⚠  {text}{RESET}")
def ask(prompt=""):    return input(f"\n{BOLD}{MAGENTA}  You ›{RESET} {prompt}").strip()
def bot(text, width=70):
    wrapped = textwrap.fill(text, width=width, subsequent_indent="         ")
    print(f"\n  {BOLD}{CYAN}🤖 MyOura ›{RESET} {wrapped}")


# ─────────────────────────────────────────────
# AGENT REGISTRY
# ─────────────────────────────────────────────

AGENTS = {
    "1": {
        "key":   "sleep",
        "name":  "Sleep & Recovery Specialist",
        "icon":  "😴",
        "desc":  "Sleep scores, stages (deep/REM/light), sleep debt, bedtime coaching",
        "color": BLUE,
        "agent_module": "agents.sleep_agent.sleep_agent.SleepAgent",
    },
    "2": {
        "key":   "hrv",
        "name":  "HRV & Heart Health Analyst",
        "icon":  "💓",
        "desc":  "HRV trends, resting HR, 30d baseline, 7-day Transformer forecast, recovery status",
        "color": RED,
        "agent_module": "agents.health_coach.health_coach_graph (hrv tools)",
    },
    "3": {
        "key":   "activity",
        "name":  "Activity & Movement Coach",
        "icon":  "🏃",
        "desc":  "Steps, calories, Zone 2, VO2max estimate, Green/Amber/Red day framework",
        "color": GREEN,
        "agent_module": "agents.activity_agent.activity_agent.ActivityAgent",
    },
    "4": {
        "key":   "stress",
        "name":  "Stress & Mindfulness Guide",
        "icon":  "🧠",
        "desc":  "Stress score, HRV–stress coupling, breathwork protocols, resilience coaching",
        "color": YELLOW,
        "agent_module": "agents.stress_agent (stress tools)",
    },
    "5": {
        "key":   "readiness",
        "name":  "Readiness & Vitals Dashboard",
        "icon":  "⚡",
        "desc":  "5-dimension composite readiness score (HRV, sleep, activity, HR, temp)",
        "color": CYAN,
        "agent_module": "models.ml.health_models.ReadinessScoringModel",
    },
    "6": {
        "key":   "explore",
        "name":  "Explore Sessions Guide",
        "icon":  "🧘",
        "desc":  "Personalised meditation, breathwork, sleep & learn session recommendations",
        "color": MAGENTA,
        "agent_module": "agents.explore_agent.explore_agent.ExploreAgent",
    },
    "7": {
        "key":   "womens_health",
        "name":  "Women's Health & Nutrition",
        "icon":  "🌸",
        "desc":  "Cycle-phase training, hormone-aware HRV, menstrual health & nutrition",
        "color": MAGENTA,
        "agent_module": "agents.nutrition_agent.womens_health_agent.WomensHealthAgent",
    },
    "8": {
        "key":   "ml",
        "name":  "ML Predictions & Forecasting",
        "icon":  "🤖",
        "desc":  "Sleep prediction (GBM), anomaly detection (IsolationForest), interventions (KNN)",
        "color": WHITE,
        "agent_module": "models.ml.health_models",
    },
    "9": {
        "key":   "dl",
        "name":  "Deep Learning Insights",
        "icon":  "🧬",
        "desc":  "Sleep stage LSTM classification, HRV Transformer forecasting (7-day horizon)",
        "color": BLUE,
        "agent_module": "models.deep_learning.health_deep_models",
    },
    "10": {
        "key":   "general",
        "name":  "General Health Companion",
        "icon":  "💍",
        "desc":  "Any health question — routes to the right specialist automatically",
        "color": WHITE,
        "agent_module": "agents.health_coach.health_coach_graph.health_coach_graph",
    },
}


# ─────────────────────────────────────────────
# BOT CLASS
# ─────────────────────────────────────────────

class MyOuraBot:
    """
    Conversational health companion that surfaces all MyOura agents.
    Each agent session is pre-loaded with the user's real health data as ground truth.
    """

    def __init__(
        self,
        user_id: str = "user_001",
        guardrail_enabled: bool = False,
        shadow_mode: bool = False,
    ):
        self.user_id      = user_id
        self.user_profile = MOCK_USERS.get(user_id, MOCK_USERS["user_001"])
        self.health_data  = get_mock_health_data(user_id)
        self.active_agent: Optional[str] = None
        self.conversation_turns = 0

        # Optional Qwen3Guard safety layer
        # Set env var so Qwen3GuardClient picks up shadow mode at construction time.
        # We restore the previous value after constructing the client to avoid
        # leaking into tests or subprocesses.
        self.guardrail_active = guardrail_enabled or shadow_mode
        self.shadow_mode      = shadow_mode

        _prev = os.environ.get("GUARDRAIL_SHADOW_MODE")
        if shadow_mode:
            os.environ["GUARDRAIL_SHADOW_MODE"] = "true"
        elif "GUARDRAIL_SHADOW_MODE" in os.environ:
            del os.environ["GUARDRAIL_SHADOW_MODE"]

        self.guard = (
            Qwen3GuardClient(enabled=True)
            if self.guardrail_active else None
        )

        # Restore previous value
        if _prev is not None:
            os.environ["GUARDRAIL_SHADOW_MODE"] = _prev
        elif "GUARDRAIL_SHADOW_MODE" in os.environ and not shadow_mode:
            del os.environ["GUARDRAIL_SHADOW_MODE"]

    # ── SCREENS ──────────────────────────────

    def show_welcome(self):
        data_src = self.health_data.get("source", "mock")
        print(f"\n{'═'*66}")
        print(f"{BOLD}{CYAN}{'  💍  MyOura — Personal Health Intelligence Platform':^66}{RESET}")
        print(f"{'═'*66}")
        print(f"  {DIM}LangGraph Agents · RAG · ML/DL Models · Oura Ring Data{RESET}")
        if self.guardrail_active:
            mode = f"{YELLOW}SHADOW (log-only){RESET}" if self.shadow_mode else f"{RED}ACTIVE (blocking){RESET}"
            print(f"  {YELLOW}🛡  Qwen3Guard Safety:{RESET} {mode}")
        print(f"  {DIM}Data source: {data_src}{RESET}")
        print()

        name  = self.user_profile.get("name", self.user_id)
        goal  = self.user_profile.get("primary_goal", "health").replace("_", " ").title()
        ready = self.health_data["readiness_score"]

        bot(
            f"Hello {name}! 👋  I'm your MyOura AI health companion. "
            f"Your focus is {goal}. Today's readiness score is {ready}/100. "
            f"Here are the agents at your service:"
        )

    def show_agent_menu(self):
        print()
        for key, agent in AGENTS.items():
            col  = agent["color"]
            print(f"  {BOLD}{col}[{key:>2}]{RESET} {agent['icon']}  {BOLD}{agent['name']}{RESET}")
            print(f"        {DIM}{agent['desc']}{RESET}")
        print()
        print(f"  {BOLD}[0]{RESET}  🚪  Exit")
        print(f"  {BOLD}[?]{RESET}  ❓  What can you help me with?")
        print()

    def show_health_snapshot(self):
        d = self.health_data
        subheader("Your Health Snapshot  (ground truth from ring data)")
        print()
        rows = [
            ("Readiness",     f"{d['readiness_score']}/100"),
            ("Sleep Score",   f"{d['sleep_score']}/100"),
            ("Sleep Debt",    f"{d['sleep_debt_7d_hours']}h this week"),
            ("Deep Sleep",    f"{d['deep_sleep_minutes']} min last night"),
            ("REM Sleep",     f"{d['rem_sleep_minutes']} min last night"),
            ("HRV",           f"{d['hrv_rmssd_ms']} ms  (baseline {d['hrv_baseline_30d_ms']} ms · {d['hrv_trend']})"),
            ("Resting HR",    f"{d['resting_hr_bpm']} bpm"),
            ("Steps",         f"{d['steps_today']:,}"),
            ("Active Cal",    f"{int(d['active_calories'])} kcal"),
            ("Stress Score",  f"{d['stress_score']}/100"),
            ("Mindfulness",   f"{d['mindful_minutes_today']} min today"),
            ("Temp Delta",    f"{d['temperature_delta_c']:+.2f}°C from baseline"),
        ]
        for label, value in rows:
            print(f"  {GREEN}▸{RESET} {BOLD}{label:<16}{RESET} {value}")

    # ── ROUTING ──────────────────────────────

    def route_agent(self, choice: str) -> bool:
        """Route to selected agent. Returns False if user chose to exit."""
        if choice == "0":
            bot("Goodbye! Keep up the healthy habits. See you tomorrow. 💪")
            return False
        if choice == "?":
            self._show_help()
            return True
        if choice not in AGENTS:
            warn("Please enter a number from the menu above (1–10), 0, or ?")
            return True

        agent = AGENTS[choice]
        self.active_agent = agent["key"]
        header(f"{agent['icon']}  {agent['name']}  │  module: {agent['agent_module']}")
        self.show_health_snapshot()
        self._run_agent_loop(agent)
        self.active_agent = None
        return True

    def _run_agent_loop(self, agent: dict):
        self._agent_welcome(agent["key"])
        while True:
            raw = ask("Your question  (or 'back' / 'exit'): ")
            if not raw:
                continue
            if raw.lower() in ("back", "b", "menu"):
                bot("Returning to the main menu.")
                break
            if raw.lower() in ("exit", "quit", "q"):
                bot("Goodbye! Stay healthy. 💪")
                raise SystemExit

            # Qwen3Guard pre-flight
            if self.guard:
                is_safe, blocked_msg = apply_guardrail(raw, self.guard)
                if not is_safe:
                    if blocked_msg:
                        bot(blocked_msg)
                    continue  # silent block if blocked_msg is None

            self.conversation_turns += 1
            self._handle_message(agent["key"], raw)

    # ── AGENT WELCOMES ───────────────────────

    def _agent_welcome(self, key: str):
        msgs = {
            "sleep":        "I'm your Sleep Specialist. Ask about sleep quality, stages, debt, or how to sleep better tonight.",
            "hrv":          "I'm your HRV & Heart Health Analyst. Ask about your HRV trend, recovery status, or resting heart rate.",
            "activity":     "I'm your Activity Coach. Ask about steps, calories, workout zones, VO2max, or today's training recommendation.",
            "stress":       "I'm your Stress & Mindfulness Guide. Ask about your stress score, breathwork techniques, or resilience strategies.",
            "readiness":    "I'm your Readiness Dashboard. Ask about your 5-dimension score, which dimension is limiting you, or whether today is a good day to train hard.",
            "explore":      "I'm your Explore Sessions Guide. I recommend meditation, breathwork, sleep, and learn sessions based on your physiological state.",
            "womens_health":"I'm your Women's Health Specialist. Ask about your cycle phase, hormone-aware training, HRV interpretation, or nutrition.",
            "ml":           "I'm the ML Predictions engine. Ask me to predict your sleep, detect anomalies, or recommend interventions — using the actual sklearn models.",
            "dl":           "I'm the Deep Learning module. Ask about sleep stage classification (BiLSTM), 7-day HRV forecast (Transformer), or model architecture.",
            "general":      "I'm your General Health Companion. Ask me anything — I'll route to the right specialist or synthesise across domains.",
        }
        bot(msgs.get(key, "How can I help you today?"))

    # ── MESSAGE DISPATCHERS ──────────────────

    def _handle_message(self, key: str, message: str):
        dispatch = {
            "sleep":        self._handle_sleep,
            "hrv":          self._handle_hrv,
            "activity":     self._handle_activity,
            "stress":       self._handle_stress,
            "readiness":    self._handle_readiness,
            "explore":      self._handle_explore,
            "womens_health":self._handle_womens_health,
            "ml":           self._handle_ml,
            "dl":           self._handle_dl,
            "general":      self._handle_general,
        }
        handler = dispatch.get(key, self._handle_general)
        handler(message)

    # ── SLEEP ────────────────────────────────

    def _handle_sleep(self, message: str):
        d   = self.health_data
        msg = message.lower()

        try:
            from agents.sleep_agent.sleep_agent import SleepAgent
            agent = SleepAgent()
            user_state = {
                "physiological": {
                    "sleep_score_ema":       d["sleep_score"],
                    "sleep_debt_7d":         d["sleep_debt_7d_hours"],
                    "avg_deep_minutes_7d":   d["deep_sleep_minutes"],
                    "avg_rem_minutes_7d":    d["rem_sleep_minutes"],
                    "hrv_trend":             d["hrv_trend"],
                }
            }
            result = agent.analyze(user_state, message)
            for line in result.splitlines():
                print(f"  {line}")
            return
        except Exception:
            pass  # fallback below

        if any(w in msg for w in ["score", "overall", "quality", "how"]):
            bot(
                f"Your sleep score last night was {d['sleep_score']}/100. "
                f"Deep sleep: {d['deep_sleep_minutes']} min | REM: {d['rem_sleep_minutes']} min. "
                f"{'Both are in the optimal range — excellent recovery.' if d['sleep_score'] >= 80 else 'There is room to improve — see tips below.'}"
            )
            if d["sleep_debt_7d_hours"] > 2:
                warn(f"You have {d['sleep_debt_7d_hours']}h of sleep debt this week. Consider an earlier bedtime for the next 3 nights.")

        elif any(w in msg for w in ["debt", "deficit"]):
            bot(
                f"Your 7-day sleep debt is {d['sleep_debt_7d_hours']} hours. "
                f"{'Significant — your body is running a deficit that compounds. Aim for 8h tonight.' if d['sleep_debt_7d_hours'] > 3 else 'Mild. One extra 30 min over the next few nights clears it.'}"
            )

        elif any(w in msg for w in ["deep", "rem", "light", "stage"]):
            bot(
                f"Last night: Deep = {d['deep_sleep_minutes']} min | REM = {d['rem_sleep_minutes']} min. "
                f"Targets: Deep ≥ 90 min, REM ≥ 100 min. "
                f"{'Both on track — great recovery architecture.' if d['deep_sleep_minutes'] >= 90 and d['rem_sleep_minutes'] >= 100 else 'Below target. Avoid alcohol within 3h of bed (suppresses REM) and keep room at 65–67°F (boosts deep sleep).'}"
            )

        elif any(w in msg for w in ["tip", "improve", "better", "help", "hack"]):
            bot("Science-backed sleep improvement tips personalised to your data:")
            tips = [
                "Consistent bedtime: within 30 min of your usual time — including weekends",
                "Cool bedroom: 65–67°F (18–19°C) — optimal range for deep sleep",
                "No screens 60 min before bed — blue light delays melatonin onset by ~90 min",
                "No caffeine after 2 pm — 6h half-life means it's still active at midnight",
            ]
            if d["sleep_debt_7d_hours"] > 3:
                tips.insert(0, f"Priority: clear your {d['sleep_debt_7d_hours']}h sleep debt — aim for 8h+ over the next 3 nights")
            for t in tips:
                bullet(t)

        else:
            bot(
                f"Sleep score: {d['sleep_score']}/100 | Deep: {d['deep_sleep_minutes']} min | "
                f"REM: {d['rem_sleep_minutes']} min | Debt: {d['sleep_debt_7d_hours']}h. "
                f"Ask about stages, debt, or tips to improve."
            )

    # ── HRV ──────────────────────────────────

    def _handle_hrv(self, message: str):
        d   = self.health_data
        msg = message.lower()

        trend_text = {
            "improving": f"HRV is ABOVE baseline — green light for training!",
            "declining": f"HRV is BELOW baseline — nervous system under stress. Prioritise recovery.",
            "stable":    f"HRV is stable around your baseline — normal training is fine.",
        }.get(d["hrv_trend"], "")

        if any(w in msg for w in ["trend", "direction", "going", "status"]):
            bot(
                f"HRV today: {d['hrv_rmssd_ms']} ms | 30d baseline: {d['hrv_baseline_30d_ms']} ms | "
                f"Trend: {d['hrv_trend'].upper()}. {trend_text}"
            )

        elif any(w in msg for w in ["train", "workout", "exercise", "today", "should i"]):
            if d["hrv_trend"] == "declining":
                bot(
                    f"HRV {d['hrv_rmssd_ms']} ms vs baseline {d['hrv_baseline_30d_ms']} ms (declining). "
                    f"Choose Zone 2 cardio (20–30 min, 60–70% max HR) or yoga today. "
                    f"Save hard sessions for when HRV recovers above baseline."
                )
            elif d["hrv_trend"] == "improving":
                bot(f"HRV {d['hrv_rmssd_ms']} ms is above your baseline — green day! Good conditions for moderate-to-hard training.")
            else:
                bot(f"HRV {d['hrv_rmssd_ms']} ms is stable at baseline. Normal training load is appropriate today.")

        elif any(w in msg for w in ["what", "mean", "explain", "understand", "baseline"]):
            direction = "above" if d["hrv_rmssd_ms"] > d["hrv_baseline_30d_ms"] else "below"
            bot(
                "HRV (Heart Rate Variability) measures millisecond variation between heartbeats. "
                "Higher HRV = better recovery and autonomic resilience. "
                "Lower HRV = stress, illness, or overtraining. "
                f"Your 30d personal baseline is {d['hrv_baseline_30d_ms']} ms. "
                f"Today is {d['hrv_rmssd_ms']} ms — {direction} baseline."
            )

        elif any(w in msg for w in ["forecast", "predict", "week", "7 day", "next"]):
            result = run_hrv_forecast(d)
            bot(f"Running {result['model']}:")
            print()
            info(f"Current HRV: {result['current_hrv_ms']} ms | {result['summary']}")
            subheader("7-Day HRV Forecast:")
            for day in result["forecast"]:
                pct_val = float(day["vs_baseline"].replace("%", ""))
                col = GREEN if pct_val > 0 else RED if pct_val < -5 else YELLOW
                print(f"  {col}▸{RESET} {BOLD}{day['day']} {day['date']}{RESET}  "
                      f"{day['predicted_hrv_ms']} ms  {DIM}({day['vs_baseline']} vs baseline){RESET}")
            print()
            info(f"Confidence: {result['confidence']*100:.0f}% | {result['note']}")

        else:
            bot(
                f"HRV: {d['hrv_rmssd_ms']} ms (baseline: {d['hrv_baseline_30d_ms']} ms, trend: {d['hrv_trend']}). "
                f"Ask about what this means, whether to train, or request a 7-day HRV forecast."
            )

    # ── ACTIVITY ─────────────────────────────

    def _handle_activity(self, message: str):
        d   = self.health_data
        msg = message.lower()

        try:
            from agents.activity_agent.activity_agent import activity_agent
            user_state = {
                "physiological": {
                    "hrv_rmssd_today":   d["hrv_rmssd_ms"],
                    "hrv_baseline_30d":  d["hrv_baseline_30d_ms"],
                    "readiness_ema":     d["readiness_score"],
                    "resting_hr_today":  d["resting_hr_bpm"],
                    "rhr_baseline":      56,
                },
                "behavioral": {
                    "steps_today":   d["steps_today"],
                    "avg_steps_7d":  7850,
                },
                "goal": {"primary_goal": self.user_profile.get("primary_goal", "fitness")},
            }
            result = activity_agent.analyze(user_state, message)
            for line in result.splitlines():
                print(f"  {line}")
            return
        except Exception:
            pass  # fallback

        pct       = d["steps_today"] / 8500 * 100
        steps_gap = 8500 - d["steps_today"]
        if any(w in msg for w in ["step", "walk", "move", "progress"]):
            step_msg = "Great progress — you are almost there!" if d["steps_today"] >= 8000 else f"You need {steps_gap:,} more steps — a 20-min walk closes the gap."
            bot(
                f"Steps today: {d['steps_today']:,} ({pct:.0f}% of 8,500 goal). "
                f"Active calories: {int(d['active_calories'])} kcal. "
                f"{step_msg}"
            )
        elif any(w in msg for w in ["calor", "burn", "energy"]):
            bot(
                f"Active calories today: {int(d['active_calories'])} kcal (exercise only). "
                f"Total energy expenditure including BMR: ~{int(d['active_calories']) + 1700} kcal."
            )
        elif any(w in msg for w in ["workout", "train", "exercise", "today", "should i"]):
            if d["hrv_trend"] == "declining":
                bot(
                    f"HRV is below baseline ({d['hrv_trend']}) — AMBER day. "
                    f"Recommend Zone 2 training (60–70% max HR, 20–30 min). "
                    f"Avoid HIIT until HRV returns to baseline — it would further suppress recovery."
                )
            elif d["readiness_score"] >= 80:
                bot(f"Readiness {d['readiness_score']}/100 + HRV {d['hrv_trend']} — GREEN day. "
                    f"Good conditions for hard training including HIIT or tempo work.")
            else:
                bot(f"Readiness {d['readiness_score']}/100 — AMBER day. Moderate intensity (Zone 2–3) is appropriate.")
        elif any(w in msg for w in ["vo2", "max", "fitness", "capacity"]):
            bot(
                "VO2max is the strongest predictor of longevity and cardiovascular fitness. "
                f"Based on your HRV ({d['hrv_rmssd_ms']} ms) and resting HR ({d['resting_hr_bpm']} bpm), "
                "estimated VO2max ≈ 10.8 × (HRV/RHR) mL/kg/min. "
                "Zone 2 training 3×/week for 12 weeks typically adds +2–4 mL/kg/min."
            )
        else:
            bot(
                f"Steps: {d['steps_today']:,} | Active Cal: {int(d['active_calories'])} kcal | "
                f"Readiness: {d['readiness_score']}/100 | HRV: {d['hrv_trend']}. "
                f"Ask about your steps goal, workout recommendation, calories, or VO2max."
            )

    # ── STRESS ───────────────────────────────

    def _handle_stress(self, message: str):
        d     = self.health_data
        msg   = message.lower()
        level = "low" if d["stress_score"] < 35 else "moderate" if d["stress_score"] < 65 else "high"

        if any(w in msg for w in ["score", "level", "how", "status"]):
            coupling = ""
            if d["stress_score"] > 55 and d["hrv_trend"] == "declining":
                coupling = " Elevated stress is suppressing your HRV — a breathwork session today would help both."
            bot(
                f"Stress score: {d['stress_score']}/100 ({level.upper()}). "
                f"Mindful minutes today: {d['mindful_minutes_today']} min. "
                f"{'You are managing stress well.' if level == 'low' else 'Moderate stress — a short mindfulness session would help.' if level == 'moderate' else 'High stress detected.'}"
                f"{coupling}"
            )

        elif any(w in msg for w in ["breath", "calm", "relax", "mindful", "technique", "protocol"]):
            bot("Evidence-backed stress-reduction protocols:")
            techniques = [
                "Box breathing 4-4-4-4: inhale 4s → hold 4s → exhale 4s → hold 4s. Activates parasympathetic NS in ~3 min",
                "Extended exhale: inhale 4s, exhale 6-8s. Directly stimulates vagus nerve",
                "Progressive muscle relaxation (10 min): reduces cortisol by ~15%",
                "Cold water face splash: triggers mammalian dive reflex, instantly slows heart rate",
                "20-min nature walk: reduces cortisol and improves HRV within the hour",
            ]
            for t in techniques:
                bullet(t)
            if d["mindful_minutes_today"] < 10:
                print()
                info(f"You have {d['mindful_minutes_today']} mindful minutes today — even 10 min of box breathing would make a measurable difference.")

        elif any(w in msg for w in ["hrv", "impact", "affect", "relation"]):
            bot(
                f"HRV and stress are directly coupled. Your stress score is {d['stress_score']}/100 "
                f"and HRV is {d['hrv_trend']}. "
                f"Elevated cortisol from stress suppresses parasympathetic activity, which reduces HRV. "
                f"A 10-min breathwork session typically raises HRV 8–12% within the session."
            )

        elif any(w in msg for w in ["resilience", "build", "long", "term"]):
            bot("Long-term stress resilience strategies:")
            tips = [
                "Daily 10-min mindfulness practice: measurable HRV improvement in 4 weeks (MBSR evidence)",
                "Zone 2 aerobic training 3×/week: raises vagal tone and HRV baseline over 12 weeks",
                "Sleep consistency: most underrated stress regulator — each hour of debt adds ~8 pts stress",
                "Social connection: shown to raise HRV more than individual relaxation techniques",
            ]
            for t in tips:
                bullet(t)

        else:
            bot(
                f"Stress: {d['stress_score']}/100 ({level}). Ask about techniques, "
                f"the HRV–stress relationship, or long-term resilience building."
            )

    # ── READINESS ────────────────────────────

    def _handle_readiness(self, message: str):
        msg    = message.lower()
        result = run_readiness_scoring(self.health_data)

        if any(w in msg for w in ["score", "overall", "today", "ready", "how am", "status"]):
            severity = result["severity"].replace("_", " ").upper()
            bot(f"Readiness today: {result['readiness_score']}/100 — {severity}. 5-dimension breakdown:")
            dims    = result.get("dimensions", {})
            weights = result.get("weights", {})
            for dim, score in dims.items():
                col = GREEN if score >= 75 else YELLOW if score >= 55 else RED
                w   = weights.get(dim, weights.get(dim.split("_")[0], ""))
                print(f"  {col}▸{RESET} {BOLD}{dim:<26}{RESET} {score:.0f}/100  {DIM}(weight: {w}){RESET}")

        elif any(w in msg for w in ["train", "hard", "intense", "workout", "push"]):
            s = result["readiness_score"]
            if s >= 85:
                bot(f"Readiness {s}/100 — THRIVING. Excellent day for hard training. Your body is primed for performance.")
            elif s >= 70:
                bot(f"Readiness {s}/100 — GOOD. Moderate-to-hard training is appropriate. Avoid true maximum efforts.")
            elif s >= 55:
                bot(f"Readiness {s}/100 — NEEDS ATTENTION. Light-to-moderate activity only. Prioritise sleep tonight.")
            else:
                bot(f"Readiness {s}/100 — CONCERNING. Rest or very light movement only. Your body needs recovery today.")

        elif any(w in msg for w in ["limit", "lowest", "weak", "dim", "which"]):
            dims = result.get("dimensions", {})
            if dims:
                lowest_dim = min(dims, key=dims.get)
                lowest_val = dims[lowest_dim]
                bot(
                    f"Your limiting dimension is {BOLD}{lowest_dim.replace('_', ' ').title()}{RESET} at {lowest_val:.0f}/100. "
                    f"Addressing this first will have the greatest impact on your composite readiness score."
                )

        elif any(w in msg for w in ["model", "how", "work", "algorithm", "weight"]):
            bot(
                f"The ReadinessScoringModel uses a 5-dimension weighted composite: "
                f"HRV (30%) + Sleep (25%) + Activity Balance (20%) + Heart Rate (15%) + Temperature (10%). "
                f"Each dimension is independently scored 0–100, then combined. "
                f"Your score today: {result['readiness_score']}/100 ({result['severity']})."
            )

        else:
            bot(
                f"Readiness: {result['readiness_score']}/100 ({result['severity']}). "
                f"Ask about your breakdown, which dimension is limiting you, or whether today is a good training day."
            )

    # ── EXPLORE ──────────────────────────────

    def _handle_explore(self, message: str):
        d   = self.health_data
        msg = message.lower()

        try:
            from agents.explore_agent.explore_agent import explore_agent
            category = "sleep" if "sleep" in msg else "breathe" if any(w in msg for w in ["breath", "calm", "stress"]) else "meditate" if "meditat" in msg else "all"
            result = explore_agent.recommend(
                user_id=self.user_id, query=message,
                category=category, time_of_day="evening"
            )
            sessions = result.get("recommended_sessions", [])
            if sessions:
                bot(f"Top Explore sessions matched to your current state (readiness: {d['readiness_score']}, stress: {d['stress_score']}):")
                print()
                for i, s in enumerate(sessions, 1):
                    col = CYAN if s["category"] == "sleep" else GREEN if s["category"] == "breathe" else BLUE
                    print(f"  {BOLD}{col}[{i}] {s['title']}{RESET}  {DIM}({s['duration_minutes']} min · {s['provider']} · {s['category']}){RESET}")
                    print(f"       Score: {s['recommendation_score']:.2f}")
                    for reason in s.get("recommendation_reasons", []):
                        print(f"       {DIM}• {reason}{RESET}")
                    impact = s.get("expected_impact", {})
                    if impact:
                        print(f"       {GREEN}Expected impact:{RESET} HRV {impact.get('hrv_delta_pct', 0)*100:+.0f}% · "
                              f"Stress {impact.get('stress_delta', 0):+.0f} pts")
                return
        except Exception:
            pass  # fallback

        # Fallback
        if any(w in msg for w in ["sleep", "story", "wind"]):
            bot(
                f"Based on your sleep debt ({d['sleep_debt_7d_hours']}h), I recommend: "
                f"Oura Explore → Sleep → 'Quiet Your Mind Into Sleep' (8 min). "
                f"This session targets sleep onset latency — typically −7 to −12 min for users with similar debt levels."
            )
        elif any(w in msg for w in ["breath", "calm", "stress", "anxious"]):
            bot(
                f"Based on your stress score ({d['stress_score']}/100), I recommend: "
                f"Oura Explore → Breathe → '4-7-8 Breathing' (5 min). "
                f"Expected HRV impact: +8–12% within session. Most effective before bed."
            )
        elif any(w in msg for w in ["meditat", "focus", "mindful"]):
            bot(
                f"Based on {d['mindful_minutes_today']} min of mindfulness today, I recommend: "
                f"Oura Explore → Meditate → 'Body Scan for Recovery' (10 min, Headspace). "
                f"Users with similar HRV profiles report −15 pts stress reduction after completion."
            )
        else:
            bot(
                f"Oura Explore has 4 categories: Meditate (34 sessions), Breathe (18), Sleep (26), Learn (5). "
                f"Based on your metrics today (stress: {d['stress_score']}, sleep debt: {d['sleep_debt_7d_hours']}h), "
                f"I'd prioritise the {'Sleep' if d['sleep_debt_7d_hours'] > 2 else 'Breathe' if d['stress_score'] > 50 else 'Meditate'} category tonight. "
                f"Ask about a specific category or time of day."
            )

    # ── WOMEN'S HEALTH ───────────────────────

    def _handle_womens_health(self, message: str):
        d   = self.health_data
        msg = message.lower()

        try:
            from agents.nutrition_agent.womens_health_agent import WomensHealthAgent
            agent = WomensHealthAgent()
            user_state = {
                "physiological": {
                    "hrv_rmssd_today":   d["hrv_rmssd_ms"],
                    "hrv_baseline_30d":  d["hrv_baseline_30d_ms"],
                    "readiness_ema":     d["readiness_score"],
                    "temperature_delta": d["temperature_delta_c"],
                },
                "goal": {"primary_goal": self.user_profile.get("primary_goal", "sleep_quality")},
                "identity": {"sex": self.user_profile.get("sex", "female")},
            }
            result = agent.analyze(user_state, message)
            for line in result.splitlines():
                print(f"  {line}")
            return
        except Exception:
            pass  # fallback

        if any(w in msg for w in ["cycle", "phase", "period", "menstrual"]):
            temp_delta = d["temperature_delta_c"]
            phase_hint = (
                "luteal" if temp_delta > 0.15 else
                "ovulatory" if abs(temp_delta) < 0.05 else
                "follicular"
            )
            phase_info = {
                "follicular": ("Days 6–13 | Rising estrogen", "Excellent time for high-intensity training and PRs", "Higher carb tolerance — performance nutrition window"),
                "ovulatory":  ("Days 14–16 | Peak estrogen, LH surge", "Peak performance window — maximum effort sessions", "Maintain protein and hydration for peak output"),
                "luteal":     ("Days 17–28 | Rising progesterone", "Moderate intensity; reduce volume in late luteal", "Higher caloric needs; magnesium helps PMS symptoms"),
            }
            info_tuple = phase_info.get(phase_hint, phase_info["follicular"])
            bot(f"Based on your temperature delta ({temp_delta:+.2f}°C), you may be in {phase_hint.title()} phase.")
            print()
            subheader("Cycle Phase Guidance:")
            print(f"  {BOLD}{GREEN}Phase:{RESET}     {info_tuple[0]}")
            print(f"  {BOLD}{GREEN}Training:{RESET}  {info_tuple[1]}")
            print(f"  {BOLD}{GREEN}Nutrition:{RESET} {info_tuple[2]}")
            print()
            info("Oura tracks basal body temperature to detect cycle phases — temperature shift of +0.3°C after ovulation is a key marker.")

        elif any(w in msg for w in ["hrv", "variability", "baseline"]):
            bot(
                "HRV varies naturally across the menstrual cycle. "
                f"Your HRV today is {d['hrv_rmssd_ms']} ms (trend: {d['hrv_trend']}). "
                "HRV is typically highest in the follicular phase (rising estrogen boosts vagal tone) "
                "and lowest during the menstrual phase. "
                "Don't compare to daily fluctuations — use a 30d rolling baseline like Oura does."
            )

        elif any(w in msg for w in ["train", "workout", "exercise"]):
            temp_delta = d["temperature_delta_c"]
            if temp_delta > 0.15:
                bot(
                    f"Temperature delta {temp_delta:+.2f}°C suggests luteal phase — "
                    "progesterone raises basal body temperature and reduces heat tolerance. "
                    "Train in cooler conditions, reduce volume by 10–20%, and monitor HRV closely."
                )
            else:
                bot(
                    f"Temperature delta {temp_delta:+.2f}°C and HRV {d['hrv_rmssd_ms']} ms suggest "
                    "you are likely in follicular/ovulatory phase — your peak performance window. "
                    "Estrogen boosts muscle protein synthesis and pain tolerance. "
                    "Ideal time for strength PRs and high-intensity work."
                )

        elif any(w in msg for w in ["nutrition", "food", "eat", "diet"]):
            bot("Cycle-phase nutrition guidance:")
            tips = [
                "Menstrual (Days 1-5): Iron-rich foods (lentils, spinach, red meat); anti-inflammatory omega-3s",
                "Follicular (Days 6-13): Higher carb tolerance — complex carbs for performance",
                "Ovulatory (Days 14-16): Protein + hydration for peak output; antioxidants",
                "Luteal (Days 17-28): Higher caloric needs (+100-300 kcal); magnesium glycinate for PMS (300 mg/night)",
            ]
            for t in tips:
                bullet(t)

        else:
            sex = self.user_profile.get("sex", "")
            if sex == "male":
                bot("This agent is focused on women's health and cycle tracking. For other health questions, use the General Companion [10] or another specialist.")
            else:
                bot(
                    f"I can help with: cycle phase guidance, hormone-aware HRV interpretation, "
                    f"phase-specific training, and nutritional strategies. "
                    f"Your temperature delta today is {d['temperature_delta_c']:+.2f}°C from baseline. "
                    f"Ask about your cycle phase, training, or nutrition."
                )

    # ── ML MODELS ────────────────────────────

    def _handle_ml(self, message: str):
        d   = self.health_data
        msg = message.lower()

        if any(w in msg for w in ["predict", "sleep predict", "tomorrow", "tonight", "score"]):
            result = run_sleep_prediction(d)
            bot(f"Running {result['model']}:")
            print()
            info(f"Predicted sleep score: {BOLD}{result['predicted_score']}/100{RESET}  (confidence: {result['confidence']*100:.0f}%)")
            subheader("Top drivers:")
            for dr in result["top_drivers"]:
                col = RED if dr.get("impact") == "negative" else GREEN
                imp = dr.get("importance", 0)
                print(f"  {col}▸{RESET} {dr['feature']}  {DIM}(importance: {imp:.2f}){RESET}")
            print()
            info(f"Recommendation: {result['recommendation']}")

        elif any(w in msg for w in ["anomal", "unusual", "sick", "illness", "detect", "flag"]):
            result = run_anomaly_detection(d)
            bot(f"Running {result['model']}:")
            print()
            status_str = f"{RED}ANOMALY DETECTED{RESET}" if result["is_anomaly"] else f"{GREEN}NO ANOMALY{RESET}"
            info(f"Status: {status_str}  (isolation score: {result.get('anomaly_score', result.get('signals', ''))})")
            subheader("Signals detected:")
            for sig in result.get("signals", result.get("signals_detected", [])):
                bullet(sig)
            print()
            info(f"Recommendation: {result['recommendation']}")

        elif any(w in msg for w in ["recommend", "intervention", "what should", "suggest", "action"]):
            recs = run_intervention_recommendations(d)
            bot("Running InterventionRecommender (KNN Collaborative Filtering on similar-user patterns):")
            for i, rec in enumerate(recs, 1):
                print()
                print(f"  {BOLD}{CYAN}[{i}]{RESET} {BOLD}{rec['intervention']}{RESET}")
                cat    = rec.get("category", "")
                rate   = rec.get("predicted_success_rate", 0)
                basis  = rec.get("basis", "")
                print(f"      {DIM}Category: {cat} | Predicted success: {rate*100:.0f}%{RESET}")
                print(f"      {DIM}{basis}{RESET}")

        elif any(w in msg for w in ["readiness", "score", "composite"]):
            result = run_readiness_scoring(d)
            bot(f"Running {result['model']}:")
            print()
            info(f"Readiness score: {result['readiness_score']}/100  ({result['severity']})")
            dims = result.get("dimensions", {})
            for dim, score in dims.items():
                col = GREEN if score >= 75 else YELLOW if score >= 55 else RED
                print(f"  {col}▸{RESET} {BOLD}{dim:<26}{RESET} {score:.0f}/100")

        elif any(w in msg for w in ["how", "what", "explain", "model", "work", "algorithm", "architecture"]):
            bot("MyOura's ML model stack (classical sklearn models):")
            models_info = [
                ("SleepQualityPredictor", "GradientBoostingRegressor (n_estimators=200, lr=0.05)", "Predicts tomorrow's sleep score from HRV, stress, activity, lifestyle signals"),
                ("HealthAnomalyDetector", "IsolationForest (contamination=0.05, n_estimators=100)", "Detects physiological anomalies vs your 30-day personal baseline"),
                ("InterventionRecommender", "KNN Collaborative Filtering (cosine similarity, k=10)", "Finds users with similar health patterns, surfaces their successful interventions"),
                ("ReadinessScoringModel", "Weighted 5-dimension composite", "HRV×30% + Sleep×25% + Activity×20% + HR×15% + Temp×10%"),
            ]
            for name, algo, purpose in models_info:
                print()
                print(f"  {BOLD}{CYAN}{name}{RESET}")
                print(f"  {DIM}Algorithm: {algo}{RESET}")
                print(f"  {GREEN}▸{RESET} {purpose}")

        else:
            bot(
                "I can run: sleep score prediction, anomaly detection, intervention recommendations, "
                "or readiness scoring. Try: 'predict my sleep', 'detect anomalies', "
                "'recommend interventions', or 'explain the models'."
            )

    # ── DEEP LEARNING ────────────────────────

    def _handle_dl(self, message: str):
        d   = self.health_data
        msg = message.lower()

        if any(w in msg for w in ["sleep stage", "stage", "classify", "lstm", "rem", "deep"]):
            result = run_sleep_stage_classification(d)
            bot(f"Running {result['model']}:")
            print()
            subheader("Last Night's Sleep Stage Classification:")
            for stage, value in result.get("last_night_stages", {}).items():
                col = CYAN if stage == "deep" else BLUE if stage == "rem" else DIM
                print(f"  {col}▸{RESET} {BOLD}{stage.upper():<8}{RESET}  {value}")
            print()
            subheader("Model Insights:")
            for insight in result.get("insights", []):
                bullet(insight)
            print()
            info(result.get("oura_vs_clinical", ""))

        elif any(w in msg for w in ["forecast", "hrv predict", "transformer", "7 day", "next week"]):
            result = run_hrv_forecast(d)
            bot(f"Running {result['model']}:")
            print()
            info(f"Current HRV: {result['current_hrv_ms']} ms | {result['summary']}")
            subheader("7-Day HRV Forecast:")
            for day in result["forecast"]:
                pct_val = float(day["vs_baseline"].replace("%", ""))
                col = GREEN if pct_val > 0 else RED if pct_val < -5 else YELLOW
                print(f"  {col}▸{RESET} {BOLD}{day['day']} {day['date']}{RESET}  "
                      f"{day['predicted_hrv_ms']} ms  {DIM}({day['vs_baseline']} vs baseline){RESET}")
            print()
            info(f"Confidence: {result['confidence']*100:.0f}% | {result['note']}")

        elif any(w in msg for w in ["how", "explain", "architecture", "model", "work", "lstm", "transformer"]):
            bot("MyOura's deep learning model stack (PyTorch):")
            print()
            print(f"  {BOLD}{CYAN}SleepStageLSTM{RESET}")
            print(f"  {DIM}Architecture: Bidirectional LSTM + Multi-head Attention (4 classes: awake/light/deep/rem){RESET}")
            print(f"  {GREEN}▸{RESET} Input: 12 timesteps × 5 features (HR, HRV, motion, temperature, SpO2)")
            print(f"  {GREEN}▸{RESET} BiLSTM hidden=128, layers=2, dropout=0.3")
            print(f"  {GREEN}▸{RESET} Multi-head Attention: 4 heads over the LSTM output sequence")
            print(f"  {GREEN}▸{RESET} Mean-pool → Linear(256→64→4) classifier")
            print(f"  {GREEN}▸{RESET} Supports per-user fine-tuning on personal sleep data")
            print()
            print(f"  {BOLD}{CYAN}HRVForecaster{RESET}")
            print(f"  {DIM}Architecture: Transformer Encoder (d_model=64, heads=4, layers=3, 7-day horizon){RESET}")
            print(f"  {GREEN}▸{RESET} Input: 30-day sequence × 8 features (HRV, HR, sleep, steps, stress, temp, activity, readiness)")
            print(f"  {GREEN}▸{RESET} Self-attention captures long-range dependencies across 30 days of data")
            print(f"  {GREEN}▸{RESET} Last-timestep encoding → Linear projection → 7 daily HRV predictions")
            print(f"  {GREEN}▸{RESET} Fine-tunable to individual user's physiological pattern")
            print()
            print(f"  {BOLD}{CYAN}ReadinessDNN{RESET}")
            print(f"  {DIM}Architecture: 4-layer Dense Network (15 → 128 → 64 → 32 → 1){RESET}")
            print(f"  {GREEN}▸{RESET} BatchNorm + Dropout (0.3) for regularisation")
            print(f"  {GREEN}▸{RESET} Sigmoid output scaled to 0–100 readiness score")

        else:
            bot(
                "I can run: sleep stage classification (BiLSTM+Attention) or 7-day HRV forecast (Transformer). "
                "Ask about 'sleep stages', 'hrv forecast', or 'explain the architecture'."
            )

    # ── GENERAL ──────────────────────────────

    def _handle_general(self, message: str):
        d   = self.health_data
        msg = message.lower()

        # Try the real LangGraph health coach first
        if any(w in msg for w in ["insight", "analyse", "analyze", "full", "complete", "overview"]):
            self._run_health_coach_graph(message)
            return

        # Keyword routing to specialists
        if any(w in msg for w in ["sleep", "rest", "tired", "insomnia", "rem", "deep"]):
            self._handle_sleep(message)
        elif any(w in msg for w in ["hrv", "heart rate variability", "recovery"]):
            self._handle_hrv(message)
        elif any(w in msg for w in ["stress", "anxious", "calm", "breath", "mindful"]):
            self._handle_stress(message)
        elif any(w in msg for w in ["step", "activ", "workout", "calor", "zone", "vo2"]):
            self._handle_activity(message)
        elif any(w in msg for w in ["predict", "model", "ml", "machine learn", "sklearn"]):
            self._handle_ml(message)
        elif any(w in msg for w in ["forecast", "lstm", "transformer", "deep learn", "neural"]):
            self._handle_dl(message)
        elif any(w in msg for w in ["explore", "meditat", "session"]):
            self._handle_explore(message)
        elif any(w in msg for w in ["cycle", "women", "hormone", "menstrual", "nutrition"]):
            self._handle_womens_health(message)
        elif any(w in msg for w in ["readiness", "ready", "vitals"]):
            self._handle_readiness(message)
        elif any(w in msg for w in ["agent", "help", "what can", "option", "menu"]):
            self._show_help()
        else:
            bot(
                f"Based on your data today — readiness {d['readiness_score']}/100, "
                f"sleep {d['sleep_score']}/100, HRV {d['hrv_trend']} — "
                f"I'd suggest focusing on "
                f"{'recovery and sleep quality' if d['readiness_score'] < 65 else 'maintaining habits and considering a moderate workout'}. "
                f"Type 'menu' to choose a specialist, or ask me anything."
            )

    def _run_health_coach_graph(self, message: str):
        """Attempt to invoke the full LangGraph health coach for cross-domain analysis."""
        try:
            from agents.health_coach.health_coach_graph import health_coach_graph
            from langchain_core.messages import HumanMessage
            if health_coach_graph is None:
                raise RuntimeError("Graph not compiled")

            d          = self.health_data
            user_state = {
                "physiological": {
                    "sleep_score_ema":  d["sleep_score"],
                    "sleep_debt_7d":    d["sleep_debt_7d_hours"],
                    "hrv_trend":        d["hrv_trend"],
                    "hrv_pct_change_7d": (d["hrv_rmssd_ms"] - d["hrv_baseline_30d_ms"]) / max(1, d["hrv_baseline_30d_ms"]),
                    "readiness_ema":    d["readiness_score"],
                    "avg_stress_7d":    d["stress_score"],
                },
                "behavioral": {
                    "avg_steps_7d":         d["steps_today"],
                    "avg_mindful_minutes_7d": d["mindful_minutes_today"],
                },
                "goal": {"primary_goal": self.user_profile.get("primary_goal", "sleep_quality")},
                "derived": {"recovery_composite": d["readiness_score"]},
            }

            state = {
                "messages":             [HumanMessage(content=message)],
                "user_id":              self.user_id,
                "user_state":           user_state,
                "active_agent":         "general_agent",
                "tool_call_iterations": 0,
                "should_respond":       True,
                "current_insight":      None,
                "grounded_context":     "",
                "routing_reason":       "",
            }

            final_state = health_coach_graph.invoke(state)
            messages    = final_state.get("messages", [])
            ai_response = ""
            for msg_obj in reversed(messages):
                content = getattr(msg_obj, "content", None)
                if content and not getattr(msg_obj, "tool_calls", None):
                    ai_response = content
                    break

            if ai_response:
                agent_used = final_state.get("active_agent", "general_agent")
                subheader(f"LangGraph Health Coach → {agent_used}")
                for line in ai_response.splitlines():
                    print(f"  {line}")
                return
        except Exception as exc:
            pass  # fall through to simple response

        self._handle_general(message)

    # ── HELP ─────────────────────────────────

    def _show_help(self):
        bot("Here's a quick guide to all 10 agents:")
        print()
        for key, agent in AGENTS.items():
            print(f"  {BOLD}{agent['color']}[{key:>2}]{RESET} {agent['icon']} {BOLD}{agent['name']}{RESET}")
            print(f"       {DIM}{agent['desc']}{RESET}")
            print(f"       {DIM}Module: {agent['agent_module']}{RESET}")
        print()
        info("ML Agent [8]:  sklearn models — GBM sleep prediction, IsolationForest anomaly, KNN interventions")
        info("DL Agent [9]:  PyTorch models — BiLSTM sleep staging, Transformer HRV forecasting")
        info("General [10]:  routes through the full LangGraph health coach graph when an API key is set")
        if self.guardrail_active:
            mode = "shadow (log-only)" if self.shadow_mode else "active (blocking)"
            info(f"Qwen3Guard: {mode} — screening all messages pre-agent")

    # ── MAIN LOOP ────────────────────────────

    def run(self):
        self.show_welcome()

        while True:
            self.show_agent_menu()
            choice = ask("Select an agent [1–10], 0 to exit, ? for help: ")

            if not choice:
                continue

            try:
                should_continue = self.route_agent(choice)
                if not should_continue:
                    break
            except SystemExit:
                break
            except KeyboardInterrupt:
                print()
                bot("Session interrupted. Stay healthy!")
                break

        print(f"\n{DIM}  Session ended · {self.conversation_turns} turns{RESET}\n")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MyOura Conversational Health Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m bot.myoura_bot
  python -m bot.myoura_bot --user user_002
  python -m bot.myoura_bot --guardrail
  python -m bot.myoura_bot --shadow-guard
  python -m bot.myoura_bot --list-users
        """,
    )
    parser.add_argument(
        "--user", default="user_001",
        help=f"User ID to load (default: user_001). Available: {list(MOCK_USERS.keys())[:6]}…"
    )
    parser.add_argument(
        "--guardrail", action="store_true",
        help="Enable Qwen3Guard safety screening with active blocking"
    )
    parser.add_argument(
        "--shadow-guard", action="store_true",
        help="Enable Qwen3Guard in shadow mode (log-only, no blocking)"
    )
    parser.add_argument(
        "--list-users", action="store_true",
        help="List all available user IDs and exit"
    )
    args = parser.parse_args()

    if args.list_users:
        print(f"\n{BOLD}Available users:{RESET}")
        for uid, profile in MOCK_USERS.items():
            print(f"  {CYAN}{uid}{RESET}  {profile.get('name', uid)}  "
                  f"{DIM}({profile.get('primary_goal', '').replace('_', ' ')}){RESET}")
        print()
        return

    # Validate user
    if args.user not in MOCK_USERS:
        print(f"{YELLOW}⚠  User '{args.user}' not found. Using user_001.{RESET}")
        user_id = "user_001"
    else:
        user_id = args.user

    bot_instance = MyOuraBot(
        user_id=user_id,
        guardrail_enabled=args.guardrail,
        shadow_mode=args.shadow_guard,
    )
    bot_instance.run()


if __name__ == "__main__":
    main()
