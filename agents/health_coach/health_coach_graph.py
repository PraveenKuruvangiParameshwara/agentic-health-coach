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
# SHARED HEALTH TOOLS
# Data-backed tools live in agents/tools/health_tools.py (they read the
# user's real records; nothing here is hardcoded).
# ─────────────────────────────────────────────

from agents.tools.health_tools import (  # noqa: E402
    get_sleep_analysis, get_hrv_analysis, get_activity_summary,
    get_stress_and_readiness, get_health_recommendation,
    update_user_goal, log_mindfulness_session,
    analyze_data, search_health_knowledge,
)
from agents.stress_agent.stress_agent import (  # noqa: E402
    STRESS_AGENT_TOOLS, STRESS_AGENT_SYSTEM_PROMPT,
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
6. analyze_data for quantitative "how/why has X changed" questions (pandas on the user's tables)
7. search_health_knowledge before any scientific claim; cite the [source] it returns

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
    "sleep_agent":    [get_sleep_analysis, get_hrv_analysis, get_health_recommendation,
                       analyze_data, search_health_knowledge],
    "activity_agent": ACTIVITY_AGENT_TOOLS,
    "stress_agent":   STRESS_AGENT_TOOLS,
    "explore_agent":  EXPLORE_AGENT_TOOLS,
    "general_agent":  [
        get_sleep_analysis, get_hrv_analysis, get_activity_summary,
        get_stress_and_readiness, get_health_recommendation,
        update_user_goal, log_mindfulness_session,
        analyze_data, search_health_knowledge,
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
