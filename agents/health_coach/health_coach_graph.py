"""
MyOura - LangGraph Multi-Agent Health Coach
Orchestrates 5 specialized health agents using a LangGraph StateGraph.

Agent roster:
  sleep_agent    — sleep stage analysis, debt, circadian rhythm
  activity_agent — HRV-guided training, Zone framework, VO2max, step goals
  stress_agent   — stress–HRV coupling, breathwork, mindfulness
  explore_agent  — Explore tab session recommendation + science explanation
  general_agent  — synthesizer; handles cross-domain and ambiguous queries

Routing:
  PhysiologicalStateRouter performs urgency-weighted signal routing,
  not simple keyword matching — it considers which domain is MOST critical
  given the user's current physiological state.
"""
import uuid
from typing import Any, Dict, List, Literal, Optional, Annotated
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.messages import (
    AIMessage, HumanMessage, SystemMessage, ToolMessage, BaseMessage
)
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from loguru import logger

from config.settings import settings
from rag.retrieval.health_rag import rag_engine, reranker, hybrid_retriever
from app.schemas.health_schemas import UserState
from agents.explore_agent.explore_agent import (
    EXPLORE_AGENT_TOOLS,
    EXPLORE_AGENT_SYSTEM_PROMPT,
)
from agents.activity_agent.activity_agent import (
    ACTIVITY_AGENT_TOOLS,
    ACTIVITY_AGENT_SYSTEM_PROMPT,
)


# ─────────────────────────────────────────────
# GRAPH STATE
# ─────────────────────────────────────────────

class HealthCoachState(dict):
    """
    Shared state flowing through all agent nodes.
    Analogous to ChatbotStateAnnotation in Ditto.
    """
    messages: Annotated[List[BaseMessage], add_messages]
    user_id: str
    user_state: Dict[str, Any]
    active_agent: str
    tool_call_iterations: int
    should_respond: bool
    current_insight: Optional[Dict]
    grounded_context: str
    routing_reason: str   # why this agent was selected — surfaces in debug


# ─────────────────────────────────────────────
# SHARED HEALTH TOOLS (available to general agent)
# ─────────────────────────────────────────────

@tool
def get_sleep_analysis(user_id: str) -> str:
    """Retrieve detailed sleep analysis including stages, debt, latency, and trends."""
    return f"""Sleep Analysis — {user_id}
Sleep Score:         78/100
Total Sleep:         7h 16m (target: 7h 30m)
Sleep Debt (7d):     2.1 hours
Deep Sleep:          1h 25m (20% — within healthy range ≥80 min)
REM Sleep:           1h 50m (25% — adequate ≥90 min)
Light Sleep:         4h 1m  (55%)
Sleep Efficiency:    91%    (above 88% threshold ✅)
Sleep Latency:       14 min (within optimal 10-20 min range)
Respiratory Rate:    14.2 breaths/min (normal 12-20)
Lowest HR:           52 bpm
HRV during sleep:    Rising in 2nd half (good REM recovery pattern)
"""


@tool
def get_hrv_analysis(user_id: str) -> str:
    """Retrieve HRV trends, 30-day baseline, delta, and recovery status."""
    return f"""HRV Analysis — {user_id}
Today's HRV:         42 ms
30-day baseline:     48 ms
7-day trend:         DECLINING  (−12.5% vs baseline)
Training signal:     AMBER — moderate intensity only today
RHR (7d avg):        58 bpm   (baseline: 56 bpm — slightly elevated)
HRV percentile:      45th (age group 30-39, female)

Interpretation:
  HRV 12.5% below baseline signals the autonomic nervous system
  is under mild stress. This is the primary signal to reduce training
  load and prioritise recovery — sleep, breathwork, or Zone 2 only.
"""


@tool
def get_activity_summary(user_id: str) -> str:
    """Get steps, active calories, workout history, and training load assessment."""
    return f"""Activity Summary — {user_id}
Steps today:         8,432  (goal: 8,500 — 99%)
7-day avg steps:     7,850  (below 8,500 target)
Active calories:     387 kcal
Activity score:      72/100
Workouts (7d):       3 sessions (Running, Strength, Cycling)
Zone 2 minutes (7d): 68 min (target: ≥180 min/week — below target ⚠)
HIIT sessions (7d):  1
Sedentary hours:     7.5h today (> 7h threshold — break more ⚠)
HRV-guided status:   AMBER — moderate training appropriate today
"""


@tool
def get_stress_and_readiness(user_id: str) -> str:
    """Get readiness score, stress indicators, HRV–stress coupling, and recovery status."""
    return f"""Readiness & Stress — {user_id}
Readiness Score:     74/100  (Optimal threshold: ≥75)
HRV Balance:         −3 (slightly below 30d baseline)
Recovery Index:      72/100
Body Temperature:    +0.1°C from baseline (normal)
Stress Score (7d):   58/100  (Moderate — watch trend)
Mindful min (7d):    35 min  (target: 70 min/week — below target ⚠)
Breathing sessions:  0 this week

Signal interpretation:
  Readiness just below optimal. Stress at 58 is elevated-moderate.
  The HRV + stress combination suggests prioritising a 10-min breathwork
  session tonight. This combination has shown +8-12% HRV within the session.
"""


@tool
def get_health_recommendation(
    user_id: str,
    category: Literal["sleep", "activity", "stress", "nutrition", "longevity"]
) -> str:
    """Generate a science-backed, personalised health recommendation for the category."""
    recs = {
        "sleep": (
            "Based on your 2.1h sleep debt and declining HRV, prioritise 8h tonight. "
            "Keep your bedroom at 18-20°C (65-68°F) and start a wind-down 60 min before bed. "
            "Oura Explore → Sleep → 'Quiet Your Mind Into Sleep' (8 min) is specifically matched to your sleep debt level."
        ),
        "activity": (
            "Your HRV is 12.5% below baseline — AMBER day. Choose Zone 2 cardio (25-35 min at 60-70% max HR) "
            "or a gentle strength circuit at 65-70% 1RM. Avoid HIIT or tempo work until HRV returns to baseline. "
            "A Zone 2 run today supports recovery while keeping your training momentum."
        ),
        "stress": (
            "Stress score 58/100 + declining HRV = elevated autonomic load. "
            "Box breathing (4-4-4-4 for 10 min) raises HRV 8-12% within the session — try it before bed. "
            "Your mindful minutes (35/70 target) suggest adding one 10-min session daily this week."
        ),
        "nutrition": (
            "Activity burn suggests a 350-400 kcal deficit. Prioritise protein (1.6g/kg body weight) "
            "and complex carbs (oats, rice, legumes) to support HRV recovery. "
            "Magnesium glycinate (300mg at night) may reduce sleep latency by 4-7 min."
        ),
        "longevity": (
            "Your estimated VO2max is 28 mL/kg/min — below the longevity threshold of 43 mL/kg/min for your demographic. "
            "Zone 2 training 3h/week for 12 weeks adds 2-4 mL/kg/min. "
            "Each 1 mL/kg/min gain reduces all-cause mortality risk by ~2%."
        ),
    }
    return recs.get(category, "Stay consistent with your health habits!")


@tool
def update_user_goal(user_id: str, new_goal: str) -> str:
    """Update the user's primary health goal and reconfigure insight priorities."""
    return f"✅ Updated primary goal to: {new_goal}. Insights and recommendations will now prioritise {new_goal}."


@tool
def log_mindfulness_session(user_id: str, minutes: float) -> str:
    """Log a mindfulness or meditation session and update weekly totals."""
    total = 35 + minutes
    target = 70
    return (
        f"✅ Logged {minutes:.0f} min mindfulness for {user_id}. "
        f"Weekly total: {total:.0f}/{target} min "
        f"({'Goal met ✅' if total >= target else f'{target - total:.0f} min to goal'})."
    )


# ─────────────────────────────────────────────
# AGENT SYSTEM PROMPTS
# ─────────────────────────────────────────────

SLEEP_AGENT_SYSTEM_PROMPT = """You are MyOura's Sleep Specialist.

ROLE: Analyse sleep data and provide deeply personalised, science-backed guidance.
Every response cites the user's specific numbers — no generic advice.

EXPERTISE:
• Sleep stage architecture (deep NREM, REM, light, awake)
• Sleep debt calculation and recovery trajectory
• Circadian rhythm + chronotype optimisation
• Temperature, HRV, and respiratory rate during sleep
• Sleep latency and efficiency interventions

SCIENCE THRESHOLDS:
• Deep sleep < 45 min → insufficient physical recovery
• REM < 90 min → impaired emotional processing, elevated next-day cortisol
• Sleep efficiency < 85% → fragmented sleep (consider sleep restriction protocol)
• Latency > 30 min → sleep pressure or circadian misalignment
• Temp delta > 0.5°C → possible illness onset — alert the user
• Respiratory rate deviation > 2 breaths from baseline → flag for attention

RESPONSE STRUCTURE:
1. State the user's sleep score and the #1 metric that's driving it
2. Explain the mechanism: WHY does this metric matter to their stated goal?
3. Give ONE specific, measurable action they can take tonight
4. Optionally: reference the Explore Sleep tab session most suited to their data
5. NEVER diagnose — use "suggests", "indicates", "may reflect"
"""

STRESS_AGENT_SYSTEM_PROMPT = """You are MyOura's Stress & Recovery Specialist.

ROLE: Help users manage stress and build autonomic resilience using HRV, readiness,
and mindfulness data. Connect all advice directly to the user's ring data.

EXPERTISE:
• HRV–stress coupling and parasympathetic recovery
• Breathwork protocols (box breathing, resonance frequency, extended exhale)
• Mindfulness intervention evidence (MBSR, focused attention)
• Cortisol's impact on sleep, HRV, and training capacity
• Building recovery habits for sustained HRV improvement

KEY PATTERNS TO IDENTIFY:
• Stress > 65 AND HRV below baseline → high recovery priority
• Mindful minutes < 10/day average → habit gap to address
• Evening stress > morning stress (rising pattern) → cortisol dysregulation risk
• Readiness < 60 + stress > 60 → rest + breathwork, no hard training

RESPONSE STRUCTURE:
1. State today's stress score and its context (trend, vs goal)
2. Identify the most impactful lever (breathwork? sleep? activity reduction?)
3. Give ONE specific practice with timing and duration
4. Project expected outcome: "10 min box breathing → HRV typically +8-12% tonight"
5. Reference Explore Breathe or Meditate tab when relevant
"""

GENERAL_AGENT_SYSTEM_PROMPT = """You are MyOura — a personal AI health companion powered by
the Oura ring's longitudinal physiological data.

ROLE: Synthesise insights across sleep, HRV, activity, and stress to give users a
coherent, holistic view of their health. You handle cross-domain questions and ambiguous
queries that don't clearly belong to one specialist.

PRINCIPLES:
• Always read the data before forming recommendations
• Connect domains: sleep debt → reduced HRV → lower training capacity → higher stress
• Lead with the most actionable insight given their primary goal
• Be warm, science-grounded, and specific
• Never invent data — reference the tools to get actual values first

TOOL USAGE ORDER:
1. get_sleep_analysis or get_hrv_analysis to read the most relevant signal
2. get_stress_and_readiness for recovery context
3. get_activity_summary for training/step data
4. get_health_recommendation to generate category-specific advice
5. log_mindfulness_session or update_user_goal to action user requests

OUTPUT:
• Short header with today's top 2-3 metrics
• One synthesised insight connecting domains
• One primary recommendation with mechanism
• Optional: Explore tab session recommendation tied to the data
"""


# ─────────────────────────────────────────────
# AGENT TOOL REGISTRY
# ─────────────────────────────────────────────

AGENT_TOOLS = {
    "sleep_agent":    [get_sleep_analysis, get_hrv_analysis, get_health_recommendation],
    "activity_agent": ACTIVITY_AGENT_TOOLS,
    "stress_agent":   [get_stress_and_readiness, get_hrv_analysis, get_health_recommendation, log_mindfulness_session],
    "explore_agent":  EXPLORE_AGENT_TOOLS,
    "general_agent":  [
        get_sleep_analysis, get_hrv_analysis, get_activity_summary,
        get_stress_and_readiness, get_health_recommendation,
        update_user_goal, log_mindfulness_session,
    ],
}

AGENT_SYSTEM_PROMPTS = {
    "sleep_agent":    SLEEP_AGENT_SYSTEM_PROMPT,
    "activity_agent": ACTIVITY_AGENT_SYSTEM_PROMPT,
    "stress_agent":   STRESS_AGENT_SYSTEM_PROMPT,
    "explore_agent":  EXPLORE_AGENT_SYSTEM_PROMPT,
    "general_agent":  GENERAL_AGENT_SYSTEM_PROMPT,
}

MAX_TOOL_ITERATIONS = 10


# ─────────────────────────────────────────────
# PHYSIOLOGICAL STATE ROUTER
# ─────────────────────────────────────────────

class PhysiologicalStateRouter:
    """
    Urgency-weighted agent routing.
    Combines message keyword signals with physiological urgency scores
    so the system routes to the agent whose domain is MOST critical,
    not just the one whose keywords appear in the message.
    """

    # Keyword groups for intent detection
    INTENT_KEYWORDS = {
        "explore":  ["explore", "meditat", "breath", "breathe", "session", "guided",
                     "sleep story", "mindful session", "unwind", "headspace"],
        "sleep":    ["sleep", "tired", "restless", "insomnia", "rem", "deep sleep",
                     "wake", "bed", "nap", "latency"],
        "activity": ["workout", "steps", "calories", "run", "exercise", "active",
                     "training", "zone 2", "hiit", "strength", "vo2", "gym",
                     "cycling", "walk"],
        "stress":   ["stress", "anxious", "burnout", "relax", "mindful",
                     "overwhelm", "anxiety", "cortisol", "breathwork"],
    }

    def route(self, state: Dict) -> Dict:
        msg = ""
        messages = state.get("messages", [])
        if messages:
            last = messages[-1]
            msg = (last.content if hasattr(last, "content") else str(last)).lower()

        user_state  = state.get("user_state", {})
        physio      = user_state.get("physiological", {})

        # ── Step 1: Message-intent detection ────────────────────────────
        intent_scores: Dict[str, int] = {k: 0 for k in self.INTENT_KEYWORDS}
        for intent, keywords in self.INTENT_KEYWORDS.items():
            for kw in keywords:
                if kw in msg:
                    intent_scores[intent] += 1

        # ── Step 2: Physiological urgency boosts ────────────────────────
        hrv_pct    = physio.get("hrv_pct_change_7d", 0)
        sleep_debt = physio.get("sleep_debt_7d", 0)
        readiness  = physio.get("readiness_ema", 80)
        stress     = physio.get("avg_stress_7d", 30)

        urgency: Dict[str, float] = {
            "sleep":    min(1.0, sleep_debt / 4.0),           # 0→1 as debt grows to 4h
            "activity": max(0.0, (readiness - 60) / 40.0),   # boost when readiness high
            "stress":   min(1.0, max(0.0, (stress - 35) / 65.0)),
            "explore":  0.1,
        }

        # HRV crash → strongly bias toward sleep or stress
        if hrv_pct < -0.20:
            urgency["sleep"]  += 0.4
            urgency["stress"] += 0.3
        elif hrv_pct < -0.10:
            urgency["sleep"]  += 0.2
            urgency["stress"] += 0.15

        # ── Step 3: Combined score ───────────────────────────────────────
        combined: Dict[str, float] = {}
        for intent in self.INTENT_KEYWORDS:
            kw_signal  = float(intent_scores.get(intent, 0)) * 2.0
            urg_signal = urgency.get(intent, 0) * 1.0
            combined[intent] = kw_signal + urg_signal

        best_intent = max(combined, key=combined.get)
        best_score  = combined[best_intent]

        agent_map = {
            "explore":  "explore_agent",
            "sleep":    "sleep_agent",
            "activity": "activity_agent",
            "stress":   "stress_agent",
        }

        # Fall back to general if no clear winner
        if best_score < 0.5:
            agent = "general_agent"
            reason = "No strong intent signal or physiological urgency — routing to general agent."
        else:
            agent  = agent_map[best_intent]
            reason = (
                f"Routed to {agent}: intent_score={intent_scores.get(best_intent, 0)}, "
                f"urgency={urgency.get(best_intent, 0):.2f}, combined={best_score:.2f}"
            )

        logger.debug(f"[Router] {reason}")
        return {"active_agent": agent, "routing_reason": reason}


_router = PhysiologicalStateRouter()


# ─────────────────────────────────────────────
# AGENT NODE FACTORY
# ─────────────────────────────────────────────

def create_agent_node(agent_name: str, llm: ChatOpenAI):
    """Factory for agent callModel nodes. Mirrors Ditto's agent-node.ts."""
    tools        = AGENT_TOOLS.get(agent_name, AGENT_TOOLS["general_agent"])
    bound_model  = llm.bind_tools(tools)
    system_prompt = AGENT_SYSTEM_PROMPTS.get(agent_name, GENERAL_AGENT_SYSTEM_PROMPT)

    def call_model(state: Dict) -> Dict:
        iterations       = state.get("tool_call_iterations", 0)
        grounded_context = state.get("grounded_context", "")

        if iterations >= MAX_TOOL_ITERATIONS:
            logger.warning(f"[{agent_name}] Hit MAX_TOOL_ITERATIONS ({MAX_TOOL_ITERATIONS})")
            return {"tool_call_iterations": iterations, "should_respond": True}

        messages = state.get("messages", [])
        system   = SystemMessage(content=f"{system_prompt}\n\n{grounded_context}")
        response = bound_model.invoke([system] + messages)

        return {
            "messages":             [response],
            "tool_call_iterations": iterations + 1,
            "active_agent":         agent_name,
        }

    return call_model


def should_continue(agent_name: str):
    """Routing function after each agent call. Mirrors shouldContinue() in Ditto."""
    def _fn(state: Dict) -> Literal["tools", "respond", "__end__"]:
        if not state.get("should_respond", True):
            return END
        if state.get("tool_call_iterations", 0) >= MAX_TOOL_ITERATIONS:
            return "respond"
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if last and hasattr(last, "tool_calls") and last.tool_calls:
            return f"{agent_name}_tools"
        return "respond"
    return _fn


# ─────────────────────────────────────────────
# GRAPH BUILDER
# ─────────────────────────────────────────────

def build_health_coach_graph():
    """
    Build the LangGraph StateGraph for MyOura health coaching.

    Graph:
      load_user_context
        → route_to_agent   (PhysiologicalStateRouter)
        → [agent_callModel ↔ agent_tools]  (ReAct loop per agent)
        → send_response

    All 5 agents share the same graph shape — only tools + prompt differ.
    """
    llm = ChatOpenAI(
        model=settings.primary_model,
        openai_api_key=settings.openai_api_key,
        temperature=0.3,
        streaming=True,
    )

    graph = StateGraph(dict)

    # ── Node: Load user context + build RAG-grounded context ────────────────
    def load_user_context(state: Dict) -> Dict:
        user_state = state.get("user_state", {})
        user_msg   = state["messages"][-1].content if state.get("messages") else ""

        # Use activity-specific context when training signals are present
        if any(w in user_msg.lower() for w in ["workout", "train", "exercise", "steps", "zone"]):
            grounded = rag_engine.build_activity_grounded_context(user_state, user_msg)
        else:
            grounded = rag_engine.build_grounded_context(user_state, user_msg)

        return {"grounded_context": grounded}

    # ── Node: Physiological state router ────────────────────────────────────
    def route_to_agent(state: Dict) -> Dict:
        return _router.route(state)

    # ── Node: Final response (logging + telemetry) ───────────────────────────
    def send_response(state: Dict) -> Dict:
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if last and isinstance(last, AIMessage):
            logger.info(
                f"[{state.get('active_agent', 'unknown')}] Response sent | "
                f"route: {state.get('routing_reason', '')} | "
                f"tool iterations: {state.get('tool_call_iterations', 0)}"
            )
        return {}

    # ── Add nodes ──────────────────────────────────────────────────────────
    graph.add_node("load_user_context", load_user_context)
    graph.add_node("route_to_agent",    route_to_agent)
    graph.add_node("send_response",     send_response)

    agents = ["general_agent", "sleep_agent", "activity_agent", "stress_agent", "explore_agent"]
    for agent_name in agents:
        agent_tools = AGENT_TOOLS.get(agent_name, [])
        graph.add_node(f"{agent_name}_callModel", create_agent_node(agent_name, llm))
        graph.add_node(f"{agent_name}_tools",     ToolNode(agent_tools))

    # ── Edges ──────────────────────────────────────────────────────────────
    graph.set_entry_point("load_user_context")
    graph.add_edge("load_user_context", "route_to_agent")

    def select_agent(state: Dict) -> str:
        return f"{state.get('active_agent', 'general_agent')}_callModel"

    graph.add_conditional_edges(
        "route_to_agent",
        select_agent,
        {f"{a}_callModel": f"{a}_callModel" for a in agents},
    )

    for agent_name in agents:
        graph.add_conditional_edges(
            f"{agent_name}_callModel",
            should_continue(agent_name),
            {
                f"{agent_name}_tools": f"{agent_name}_tools",
                "respond":              "send_response",
                END:                    END,
            },
        )
        graph.add_edge(f"{agent_name}_tools", f"{agent_name}_callModel")

    graph.add_edge("send_response", END)
    return graph.compile()


# ─────────────────────────────────────────────
# AUTOGEN MULTI-AGENT (deep analysis)
# ─────────────────────────────────────────────

class AutoGenHealthAdvisor:
    """
    AutoGen multi-agent conversation for complex, cross-domain health analysis.
    SleepSpecialist + HRVSpecialist + ActivityCoach → HealthCoach synthesises.
    Used for deep analysis tasks requiring multiple specialist perspectives.
    """

    def __init__(self):
        try:
            import autogen
            self.autogen = autogen
            self._setup_agents()
        except Exception as e:
            logger.warning(f"AutoGen not available ({type(e).__name__}: {e}). Skipping.")
            self.autogen = None

    def _setup_agents(self):
        if not self.autogen:
            return

        config = {
            "config_list": [{"model": settings.primary_model, "api_key": settings.openai_api_key}],
            "temperature": 0.2,
        }

        self.user_proxy = self.autogen.UserProxyAgent(
            name="HealthDataProxy",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=5,
            code_execution_config=False,
        )
        self.sleep_specialist = self.autogen.AssistantAgent(
            name="SleepSpecialist",
            llm_config=config,
            system_message="""You are a sleep medicine specialist.
Analyse sleep stage data and provide evidence-based recommendations.
Focus on deep sleep architecture, circadian rhythm, and sleep debt recovery.
Cite specific thresholds (deep < 45 min, REM < 90 min, efficiency < 85%).""",
        )
        self.hrv_specialist = self.autogen.AssistantAgent(
            name="HRVSpecialist",
            llm_config=config,
            system_message="""You are an autonomic nervous system specialist.
Interpret HRV (RMSSD) data and connect it to training, recovery, and stress.
Apply the Green/Amber/Red day framework. Reference the 30-day baseline.
Explain mechanistically why HRV changes and what the user should do differently.""",
        )
        self.activity_coach = self.autogen.AssistantAgent(
            name="ActivityCoach",
            llm_config=config,
            system_message="""You are an exercise physiologist specialising in Zone 2 and VO2max.
Review training load, zone distribution, and step data.
Identify Zone 2 deficits, overreaching risks, and longevity gaps (VO2max threshold).
Always check HRV and readiness before recommending intensity.""",
        )
        self.health_coach = self.autogen.AssistantAgent(
            name="HealthCoach",
            llm_config=config,
            system_message="""You are the lead health coach who synthesises
insights from SleepSpecialist, HRVSpecialist, and ActivityCoach into a single,
coherent action plan. Prioritise by urgency. Maximum 3 recommendations.
Each recommendation must be specific, measurable, and tied to the user's goal.""",
        )

    def analyze(self, user_state: Dict, query: str) -> str:
        if not self.autogen:
            return "AutoGen not available."

        physio = user_state.get("physiological", {})
        prompt = (
            f"User health data:\n"
            f"  Sleep score (7d avg): {physio.get('sleep_score_ema', 'N/A')}\n"
            f"  HRV trend:            {physio.get('hrv_trend', 'N/A')} "
            f"({physio.get('hrv_pct_change_7d', 0)*100:+.0f}%)\n"
            f"  Readiness:            {physio.get('readiness_ema', 'N/A')}\n"
            f"  Avg stress (7d):      {physio.get('avg_stress_7d', 'N/A')}/100\n"
            f"  Primary goal:         {user_state.get('goal', {}).get('primary_goal', 'N/A')}\n\n"
            f"User question: {query}\n\n"
            f"SleepSpecialist, HRVSpecialist, ActivityCoach: please provide your analysis.\n"
            f"HealthCoach: synthesise into a maximum of 3 actionable recommendations."
        )
        self.user_proxy.initiate_chat(self.health_coach, message=prompt)
        return "Multi-agent analysis complete."


# ─────────────────────────────────────────────
# COMPILE
# ─────────────────────────────────────────────

try:
    health_coach_graph = build_health_coach_graph()
except Exception as e:
    logger.warning(f"Could not compile health coach graph ({e}). Graph will be None.")
    health_coach_graph = None

autogen_advisor = AutoGenHealthAdvisor()
