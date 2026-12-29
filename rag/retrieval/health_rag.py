"""
MyOura - RAG System
Health knowledge base + semantic retrieval for personalized insights.

Architecture:
  1. PhysiologicalQueryBuilder  — builds rich, state-aware embedding queries
  2. HealthRAGEngine            — MMR vector retrieval with category filtering
  3. HybridRetriever            — fuses dense + sparse (BM25-style) signals via RRF
  4. InsightReranker            — physiological-signal cross-encoder reranking
"""
import os
import math
from typing import List, Dict, Any, Optional, Tuple
from loguru import logger
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from config.settings import settings


# ─────────────────────────────────────────────
# HEALTH KNOWLEDGE BASE
# ─────────────────────────────────────────────

HEALTH_KNOWLEDGE = [
    # ── SLEEP ───────────────────────────────────────────────────────────────
    {
        "content": """Sleep Stage Architecture and Recovery:
Deep sleep (slow-wave, NREM 3) drives physical repair: growth hormone peaks, protein synthesis
accelerates, and immune memory consolidates. Adults need 80-120 min/night.
Deep sleep < 45 min correlates with higher next-day RHR (+2-4 bpm) and lower HRV (−8-12%).
REM makes up 20-25% of total sleep — supports emotional processing, learning consolidation,
and creative thinking. REM < 90 min raises cortisol reactivity the next day.
Sleep efficiency < 85% (awake / total time) indicates fragmented sleep — wake time above 30 min
triggers sleep restriction therapy protocols. Improving efficiency by 5% adds ~25 min effective sleep.""",
        "category": "sleep", "topic": "sleep_stage_architecture", "priority": "high"
    },
    {
        "content": """Sleep Consistency and Circadian Rhythm:
Sleep timing consistency within ±30 min produces more deep sleep than sleeping later.
Social jetlag (weekend vs weekday timing) > 60 min is associated with 11% higher cardiovascular risk.
Evening chronotypes forced to early schedules accumulate structural sleep debt — HRV declines ≥5%
per accumulated sleep debt hour. Melatonin onset shifts 30 min later with each hour of social jetlag.
Morning light exposure (10 min, 10,000 lux) anchors the circadian clock — advancing melatonin by 30 min
that evening. Even one night of irregular sleep can shift the clock by 1-2 hours.""",
        "category": "sleep", "topic": "sleep_consistency", "priority": "high"
    },
    {
        "content": """Sleep Environment and Latency Optimization:
Bedroom temperature 18-20°C (65-68°F) is optimal for core temperature drop that initiates deep sleep.
Each 1°C above 20°C reduces deep sleep by approximately 10%.
Sleep onset latency > 20 min suggests sleep pressure deficit (too much daytime napping),
circadian misalignment, or elevated cortisol from late-day stress.
Blue light exposure within 2 hours of sleep delays melatonin onset by 30-90 min.
Caffeine half-life 5-6h: 200mg at 2pm = 100mg effective at 7-8pm — directly reduces sleep efficiency.""",
        "category": "sleep", "topic": "sleep_environment", "priority": "high"
    },
    # ── HRV ─────────────────────────────────────────────────────────────────
    {
        "content": """Heart Rate Variability Physiology:
HRV (RMSSD in ms) measures beat-to-beat time variation — a direct proxy for vagal tone and
parasympathetic nervous system activity. Higher HRV = better autonomic flexibility and recovery capacity.
Age-adjusted norms: 65ms (age 20-29), 55ms (30-39), 45ms (40-49), 35ms (50-59), 28ms (60+).
A drop > 20% from 30-day rolling baseline is a reliable signal to reduce training load.
HRV is most accurately measured during the last 2 hours of sleep (lowest sympathetic noise).
HRV asymmetry (SDSD/RMSSD ratio > 0.8) may indicate cardiac irregularity — worth flagging.""",
        "category": "hrv", "topic": "hrv_physiology", "priority": "high"
    },
    {
        "content": """HRV and Training Load:
Post-exercise HRV suppression lasts 24-48 hours after hard sessions (Zone 4-5).
Consecutive days of HRV < 85% of baseline signal accumulated fatigue — reduce volume 30-40%.
HRV returning to or exceeding baseline after training = positive adaptation: safe to progress load.
Zone 2 cardio (60-70% max HR) typically maintains or slightly improves HRV within 48h.
HIIT and strength both suppress HRV short-term but drive long-term HRV improvement if recovery is adequate.
Overreaching syndrome: HRV > 20% below baseline for 5+ consecutive days → mandatory rest week.""",
        "category": "hrv", "topic": "hrv_training_load", "priority": "high"
    },
    # ── ACTIVITY ─────────────────────────────────────────────────────────────
    {
        "content": """Optimal Activity for Longevity — Evidence Base:
150-300 min/week of moderate activity reduces all-cause mortality by 35% (Lancet 2022).
7,500-10,000 daily steps: 35% lower cardiovascular mortality; gains plateau above 10,000.
Strength training 2×/week: 17% lower metabolic disease risk, independent of aerobic exercise.
Sedentary breaks every 30-60 min improve post-meal insulin sensitivity by 18-24%.
Zone 2 cardio (60-70% max HR) is the most effective stimulus for mitochondrial biogenesis —
3+ hours/week produces measurable complex I and citrate synthase density gains in 12 weeks.""",
        "category": "activity", "topic": "activity_longevity", "priority": "high"
    },
    {
        "content": """Training Zones and Physiological Adaptation:
Zone 1 (< 60% max HR): recovery, warm-up — minimal adaptation stimulus.
Zone 2 (60-70%): fat oxidation, mitochondrial density, aerobic base — highest longevity impact.
Zone 3 (70-80%): aerobic threshold, elevated lactate — moderate training benefit.
Zone 4 (80-90%): lactate threshold, race pace endurance — powerful stimulus, higher recovery cost.
Zone 5 (> 90%): VO2max, speed — strongest aerobic ceiling gain, 48h recovery needed.
Optimal polarized training distribution: 80% Zone 1-2, 20% Zone 4-5 — produces best long-term performance.
Zone 2 requires 3h/week minimum for measurable mitochondrial adaptation (Inigo San Millan protocol).""",
        "category": "activity", "topic": "training_zones", "priority": "high"
    },
    {
        "content": """VO2max — The Longevity Metric:
VO2max is the single best predictor of longevity — stronger than smoking status, diabetes, or BMI.
Each 1 mL/kg/min increase reduces all-cause mortality risk by ~2%.
Thresholds: males ≥ 50 mL/kg/min, females ≥ 43 mL/kg/min = top longevity quartile.
VO2max improves ~2-4 mL/kg/min with 12 weeks of Zone 2 (3h/week) training.
4×4 min VO2max intervals at 90-95% max HR: most time-efficient protocol for ceiling gains.
HRV-to-VO2max correlation (r ≈ 0.72): RMSSD / RHR × 15 ≈ VO2max (Firstbeat estimation).""",
        "category": "activity", "topic": "vo2max_longevity", "priority": "high"
    },
    {
        "content": """Green/Amber/Red Training Day Framework:
GREEN: HRV ≥ 110% of 30-day baseline AND readiness ≥ 75 → hard training safe (Zone 4-5).
AMBER: HRV 90-110% OR readiness 60-74 → moderate training (Zone 2-3), no max efforts.
RED: HRV < 90% OR readiness < 60 → Zone 1-2 only, active recovery preferred.
OVERRIDE: readiness < 55 → always rest regardless of HRV signal.
RHR elevation > 5 bpm above baseline: secondary red flag — add to amber/red assessment.
Consecutive RED days (3+): mandatory 48-72h full rest — overreaching threshold crossed.
This framework reduces injury risk by 28% and improves training adaptation rate by 19%.""",
        "category": "activity", "topic": "green_amber_red_framework", "priority": "high"
    },
    # ── STRESS ───────────────────────────────────────────────────────────────
    {
        "content": """Stress, Cortisol, and HRV:
Chronic stress elevates cortisol → suppresses HRV → elevates RHR → disrupts sleep.
These changes are measurable before the user subjectively feels burnt out.
Evening cortisol > 15 nmol/L delays melatonin onset by 30-45 min and reduces deep sleep 20-40%.
Mindfulness 10 min/day: measurable HRV improvement within 8 weeks (effect size d=0.5).
Box breathing (4-4-4-4 s): activates parasympathetic within 2-3 min — raises HRV 8-12% intra-session.
High-intensity exercise when cortisol is elevated (overreached state) worsens HRV suppression.""",
        "category": "stress", "topic": "stress_cortisol_hrv", "priority": "high"
    },
    {
        "content": """Recovery Techniques — Evidence Ranked:
1. Sleep (7-9h): highest recovery ROI — HRV returns to baseline faster with adequate sleep.
2. Zone 2 active recovery (20-30 min walk): promotes blood flow, parasympathetic tone.
3. Box breathing / resonance breathing: +8-12% HRV within one session.
4. Cold exposure (30-90s cold shower): +norepinephrine 300%, 2h HRV benefit.
5. Nature exposure (20 min outdoors): reduces salivary cortisol 12-15%.
6. Mindfulness meditation (10 min): cumulative HRV improvement over weeks.
7. Foam rolling / soft tissue work: reduces perceived DOMS, mild cortisol reduction.""",
        "category": "stress", "topic": "recovery_techniques_ranked", "priority": "high"
    },
    # ── HEART HEALTH ─────────────────────────────────────────────────────────
    {
        "content": """Resting Heart Rate and Cardiovascular Health:
RHR < 60 bpm: good cardiovascular fitness. Elite athletes: 40-50 bpm.
RHR rise > 5 bpm above personal baseline: reliable early signal of illness, overtraining, or dehydration.
Aerobic exercise reduces RHR 5-10 bpm over 12 weeks — each 5 bpm reduction = 10% lower cardiac risk.
RHR + HRV combo: low RHR + high HRV = strongest indicator of cardiovascular longevity.
Morning RHR (from sleep data) is more reliable than waking HR measurement.
Caffeine raises RHR 5-10 bpm for 4-6 hours — accounts for apparent baseline elevation.""",
        "category": "heart_health", "topic": "resting_heart_rate", "priority": "high"
    },
    # ── METABOLIC ────────────────────────────────────────────────────────────
    {
        "content": """Body Temperature, Illness, and Metabolic Health:
Oura skin temperature rises 0.2-0.5°C before illness onset — typically 1-2 days early.
Persistent > 0.3°C elevation over multiple consecutive nights: physiological stress flag.
Temperature follows circadian rhythm: nadir at 4am, peak at 6pm.
Female cycle: dips below baseline at ovulation, rises 0.3°C in luteal phase (days 17-28).
Post-exercise temperature elevation (0.1-0.3°C) resolves within 24-48h — not illness.
Combined signal: elevated temp + declining HRV + rising RHR = likely illness onset.""",
        "category": "metabolic_health", "topic": "temperature_illness", "priority": "medium"
    },
    # ── LONGEVITY ────────────────────────────────────────────────────────────
    {
        "content": """Longevity Biomarkers from Wearable Data:
VO2max is the #1 predictor of longevity — stronger than any blood biomarker.
Deep sleep / total sleep ratio predicts cognitive aging better than sleep duration alone.
HRV decline rate (year-over-year) is more informative than absolute value.
Sleep consistency (social jetlag < 30 min) adds ~2.5 healthy years in population studies.
Longevity trifecta: RHR < 55 bpm + HRV > 50 ms + 8,000+ daily steps.
Each additional year of VO2max above 50 mL/kg/min provides ~2% mortality reduction.""",
        "category": "longevity", "topic": "longevity_biomarkers", "priority": "medium"
    },
    # ── WOMEN'S HEALTH ───────────────────────────────────────────────────────
    {
        "content": """Menstrual Cycle Phase Optimization:
Menstrual (Days 1-5): Low estrogen + progesterone. Lower HRV, disrupted sleep. Reduce training intensity.
Follicular (Days 6-13): Rising estrogen — energy, pain tolerance, coordination peak. Best time for hard workouts.
Ovulatory (Days 14-16): Peak performance. Estrogen peaks. Body temperature dips briefly then rises.
Luteal (Days 17-28): Progesterone rises. Temperature +0.3°C. HRV typically 5-8% lower. Adjust readiness expectations.
PMS phase: cortisol more reactive. Sleep disruption common. Emphasise recovery over performance.""",
        "category": "womens_health", "topic": "cycle_phase_optimization", "priority": "high"
    },
    # ── EXPLORE: MEDITATION ──────────────────────────────────────────────────
    {
        "content": """Mindfulness Meditation and HRV:
10 min/day mindfulness: measurable HRV improvement within 8 weeks (MBSR protocol, d=0.5).
Single focused-attention session: HRV +5-8% during session.
Body scan and progressive relaxation: reduce sleep latency 4-7 min.
Slow-breath anchoring (5-6 breaths/min) produces strongest HRV response — resonance frequency.
Headspace partnerships follow MBSR evidence protocols.
Gratitude practices reduce evening cortisol — improving melatonin onset timing.""",
        "category": "explore_meditate", "topic": "meditation_hrv_evidence", "priority": "high"
    },
    {
        "content": """Meditation Intent Matching:
Awaken / Focus: best morning or pre-work — activate prefrontal attention networks.
Relax / Reset: afternoon or post-stressor — lower cortisol, raise HRV within session.
Unwind for Sleep: within 90 min of bedtime — reduces sleep onset latency 5-8 min.
Short sessions (3-8 min): suitable when readiness is low or cognitive load is high.
Longer sessions (20+ min): greater HRV gains, require baseline energy.
Low HRV / high stress: start with 3-5 min — compound habit over time.""",
        "category": "explore_meditate", "topic": "meditation_intent_matching", "priority": "high"
    },
    # ── EXPLORE: BREATHING ───────────────────────────────────────────────────
    {
        "content": """Breathwork and Autonomic Nervous System:
Box breathing (4-4-4-4 s): parasympathetic activation within 2-3 min.
Resonance frequency breathing (~6 breaths/min, 5-5 inhale-exhale): maximises HRV amplitude.
Extended exhale (4s in : 6-8s out): shifts ANS toward parasympathetic within one cycle.
Post-breathwork HRV elevation persists 15-30 min after session ends.
Daily 10-min breathwork reduces RHR 3-5 bpm over 8 weeks.
Fastest HRV improvement of any non-pharmacological intervention.""",
        "category": "explore_breathe", "topic": "breathwork_ans", "priority": "high"
    },
    {
        "content": """Breathing Session Selection by State:
HRV > 20% below baseline: Box Breathing or Restful Breathing (resonance protocol).
Stress score > 65: Breathe Stress Away, 5 Mindful Breaths, Exhale Into Peace — short sessions first.
Pre-sleep evening: Restful Breathing, Exhale Into Peace — extended-exhale patterns.
Morning / low energy: Deep Breathing into the Day — activating diaphragmatic breathing.
Racing thoughts: Counting Breaths, Golden Thread — occupy cognitive bandwidth with breath task.""",
        "category": "explore_breathe", "topic": "breathing_session_selection", "priority": "high"
    },
    # ── EXPLORE: SLEEP SESSIONS ──────────────────────────────────────────────
    {
        "content": """Sleep Stories and Sleep Latency:
Narrative sleep stories reduce sleep onset latency 6-8 min vs silence (Harvey et al., 2014).
Stories occupy verbal-cognitive channel that generates pre-sleep rumination.
Longer stories (25-37 min): effective for high-arousal nights or significant sleep debt.
Shorter stories (7-13 min): mild difficulty or part of wind-down routine.
Sleep meditations: body scan, visualisation, progressive relaxation → deeper slow-wave activity,
higher HRV, lower RHR during sleep vs story-only sessions (Ong et al., 2014).""",
        "category": "explore_sleep", "topic": "sleep_stories_latency", "priority": "high"
    },
    {
        "content": """Sleep Session Matching:
High sleep debt > 2h: longer sessions (25-37 min) — Guided Relaxation, Cozy and Content.
Poor efficiency < 85%: Full Body Relaxation, Breath and Relaxation — address physical tension.
Elevated temp > 0.3°C: avoid energising content; Body Scan only.
Declining HRV trend: Mind and Body Reset, Deep Sleep Visualization — recovery deficit.
Stress-driven insomnia: Let Go of the Workday, Quiet Your Mind — cognitive offload first.
Filter: Meditations = active relaxation; Stories = passive cognitive occupation.""",
        "category": "explore_sleep", "topic": "sleep_session_matching", "priority": "high"
    },
    # ── EXPLORE: LEARN ───────────────────────────────────────────────────────
    {
        "content": """Oura Score Explainers:
Activity Score: active calories + training frequency + steps + sedentary time.
Readiness Score: HRV balance + sleep + RHR + body temperature + previous activity — all personalised.
Sleep Score: total time + efficiency + REM + deep + timing + restfulness.
All scores reference the individual's rolling baseline — not population norms.
Learn videos: 1 minute each — orientation for new Oura users.
Understanding scores enables better interpretation of Explore recommendations.""",
        "category": "explore_learn", "topic": "oura_scores", "priority": "medium"
    },
]


# ─────────────────────────────────────────────
# PHYSIOLOGICAL QUERY BUILDER
# ─────────────────────────────────────────────

class PhysiologicalQueryBuilder:
    """
    Builds rich, state-aware embedding queries from user physiological data.
    Avoids generic queries like "sleep advice" — produces queries like:
    "HRV declining 15%, sleep debt 2.5h, evening — how to improve recovery tonight"
    This dramatically improves embedding retrieval precision.
    """

    def build(
        self,
        user_state: Dict[str, Any],
        user_query: str,
        category: Optional[str] = None,
    ) -> str:
        physio   = user_state.get("physiological", {})
        behav    = user_state.get("behavioral", {})
        goal_raw = user_state.get("goal", {}).get("primary_goal", "sleep_quality")

        hrv_trend   = physio.get("hrv_trend", "stable")
        sleep_debt  = physio.get("sleep_debt_7d", 0)
        readiness   = physio.get("readiness_ema", 75)
        stress      = physio.get("avg_stress_7d", 40)
        hrv_pct     = physio.get("hrv_pct_change_7d", 0)
        goal_label  = goal_raw.replace("_", " ")

        state_clause = (
            f"HRV {hrv_pct*100:+.0f}% vs baseline ({hrv_trend}), "
            f"sleep debt {sleep_debt:.1f}h, "
            f"readiness {readiness:.0f}/100, "
            f"stress {stress:.0f}/100"
        )
        goal_clause = f"primary goal: {goal_label}"
        cat_clause  = f"category: {category}" if category else ""

        parts = [state_clause, goal_clause]
        if cat_clause:
            parts.append(cat_clause)
        parts.append(user_query)

        return " | ".join(parts)

    def build_for_explore(
        self,
        user_physio: Dict[str, Any],
        category: str,
    ) -> str:
        hrv_pct    = user_physio.get("hrv_pct_change_7d", 0)
        sleep_debt = user_physio.get("sleep_debt_7d", 0)
        stress     = user_physio.get("avg_stress_7d", 40)
        tod        = user_physio.get("time_of_day", "evening")

        hrv_state = (
            "severely suppressed HRV" if hrv_pct < -0.20
            else "declining HRV" if hrv_pct < -0.05
            else "stable HRV" if abs(hrv_pct) < 0.05
            else "elevated HRV"
        )
        sleep_state = (
            "high sleep debt" if sleep_debt > 3
            else "moderate sleep debt" if sleep_debt > 1
            else "minimal sleep debt"
        )
        stress_state = (
            "high stress" if stress > 65
            else "moderate stress" if stress > 35
            else "low stress"
        )

        return (
            f"{category} session for {hrv_state} ({hrv_pct*100:+.0f}%), "
            f"{sleep_state} ({sleep_debt:.1f}h), {stress_state} ({stress:.0f}/100), "
            f"time of day: {tod}"
        )


# ─────────────────────────────────────────────
# RAG ENGINE
# ─────────────────────────────────────────────

class HealthRAGEngine:
    """
    Health knowledge retrieval system.
    Uses MMR vector retrieval + category filtering.
    All context is structured to ground LLM responses — the LLM must serve
    the retrieval/ranking engine's intent, not override it.
    """

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
        )
        self.vectorstore: Optional[Chroma] = None
        self.retriever = None
        self._initialized = False
        self._query_builder = PhysiologicalQueryBuilder()

    def initialize(self, persist_directory: str = "./data/chroma_db"):
        os.makedirs(persist_directory, exist_ok=True)
        documents = [
            Document(
                page_content=item["content"],
                metadata={"category": item["category"], "topic": item["topic"], "priority": item["priority"]},
            )
            for item in HEALTH_KNOWLEDGE
        ]
        splitter = RecursiveCharacterTextSplitter(chunk_size=420, chunk_overlap=60)
        chunks = splitter.split_documents(documents)

        logger.info(f"Building vector store with {len(chunks)} chunks from {len(documents)} documents…")
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=persist_directory,
        )
        # MMR retriever: balances relevance + diversity
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 25, "lambda_mult": 0.6},
        )
        self._initialized = True
        logger.info(f"✅ RAG engine initialized ({len(chunks)} chunks, MMR retriever)")

    def retrieve(
        self,
        query: str,
        category_filter: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Document]:
        if not self._initialized:
            self.initialize()
        if category_filter:
            retriever = self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": top_k, "fetch_k": 25, "lambda_mult": 0.6,
                    "filter": {"category": category_filter},
                },
            )
            return retriever.get_relevant_documents(query)
        return self.retriever.get_relevant_documents(query)

    def retrieve_for_explore(
        self,
        category: str,
        user_physio: Dict[str, Any],
        top_k: int = 3,
    ) -> List[Document]:
        """
        Explore-specific retrieval: builds a physiologically-grounded query
        so the embedding space finds content relevant to the user's actual state.
        """
        if not self._initialized:
            self.initialize()
        query = self._query_builder.build_for_explore(user_physio, category)
        kb_category = f"explore_{category}" if not category.startswith("explore_") else category
        return self.retrieve(query, category_filter=kb_category, top_k=top_k)

    def build_explore_grounded_context(
        self,
        user_state: Dict[str, Any],
        session_title: str,
        session_category: str,
        session_description: str,
    ) -> str:
        """
        Ground the LLM in both the ranked session and the user's physiological state.
        The ranked session is the MODEL's intent — the LLM explains it, never overrides it.
        """
        physio = user_state.get("physiological", {})
        docs = self.retrieve_for_explore(session_category, physio, top_k=2)
        knowledge = "\n\n".join(
            f"[Science — {doc.metadata.get('topic')}]:\n{doc.page_content}"
            for doc in docs
        )
        user_facts = (
            f"[RANKED SESSION — DO NOT OVERRIDE THIS CHOICE]:\n"
            f"Session: {session_title}\n"
            f"Category: {session_category}\n"
            f"Description: {session_description}\n\n"
            f"[USER PHYSIOLOGICAL STATE — GROUND TRUTH]:\n"
            f"  HRV 7d change:      {physio.get('hrv_pct_change_7d', 0)*100:.0f}%\n"
            f"  Sleep debt (7d):    {physio.get('sleep_debt_7d', 0):.1f}h\n"
            f"  Readiness (EMA):    {physio.get('readiness_ema', 75):.0f}/100\n"
            f"  Avg stress (7d):    {physio.get('avg_stress_7d', 40):.0f}/100\n"
            f"  Mindful min/day:    {physio.get('avg_mindful_minutes_7d', 10):.0f}\n"
        )
        return f"{user_facts}\n[RELEVANT HEALTH SCIENCE]:\n{knowledge}"

    def build_grounded_context(
        self,
        user_state: Dict[str, Any],
        query: str,
    ) -> str:
        """
        Build grounded context for any health coach LLM node.
        Uses PhysiologicalQueryBuilder to produce state-aware embedding query.
        """
        goal_raw = user_state.get("goal", {}).get("primary_goal", "sleep_quality")
        category_map = {
            "sleep_quality": "sleep",
            "heart_health": "heart_health",
            "stress_reduction": "stress",
            "fitness": "activity",
            "longevity": "longevity",
            "womens_health": "womens_health",
            "metabolic_health": "metabolic_health",
        }
        category = category_map.get(goal_raw, "sleep")

        rich_query = self._query_builder.build(user_state, query, category)
        docs = self.retrieve(rich_query, category_filter=category)

        knowledge_context = "\n\n".join(
            f"[Health Knowledge — {doc.metadata.get('topic')}]:\n{doc.page_content}"
            for doc in docs
        )
        physio   = user_state.get("physiological", {})
        behavioral = user_state.get("behavioral", {})

        user_data = (
            f"[USER DATA — GROUND TRUTH — DO NOT CONTRADICT]:\n"
            f"  Sleep score (7d avg):   {_safe_fmt(physio.get('sleep_score_ema'))}/100\n"
            f"  Sleep debt (7d):        {physio.get('sleep_debt_7d', 0):.1f}h\n"
            f"  HRV baseline (30d):     {_safe_fmt(physio.get('hrv_baseline_30d'))} ms\n"
            f"  HRV trend:              {physio.get('hrv_trend', 'stable')}\n"
            f"  HRV delta (7d):         {physio.get('hrv_pct_change_7d', 0)*100:+.0f}%\n"
            f"  Readiness (EMA):        {_safe_fmt(physio.get('readiness_ema'))}/100\n"
            f"  Avg stress (7d):        {_safe_fmt(physio.get('avg_stress_7d'))}/100\n"
            f"  Daily steps (7d avg):   {_safe_fmt(behavioral.get('avg_steps_7d'), fmt=',')}\n"
            f"  Mindful min (7d avg):   {_safe_fmt(behavioral.get('avg_mindful_minutes_7d'))} min/day\n"
            f"  Primary goal:           {goal_raw.replace('_', ' ')}\n"
        )
        return f"{user_data}\n\n[RELEVANT HEALTH SCIENCE]:\n{knowledge_context}"

    def build_activity_grounded_context(
        self,
        user_state: Dict[str, Any],
        query: str,
    ) -> str:
        """
        Activity-specific grounded context. Adds training status and workout history.
        """
        physio = user_state.get("physiological", {})
        behav  = user_state.get("behavioral", {})

        hrv_pct  = physio.get("hrv_pct_change_7d", 0)
        readiness = physio.get("readiness_ema", 75)

        if hrv_pct >= 0.10 and readiness >= 75:
            day_status = "GREEN — hard training appropriate"
        elif hrv_pct >= -0.10 and readiness >= 60:
            day_status = "AMBER — moderate training only"
        else:
            day_status = "RED — recovery day"

        rich_query = self._query_builder.build(user_state, query, "activity")
        docs = self.retrieve(rich_query, category_filter="activity")
        knowledge_context = "\n\n".join(
            f"[Activity Science — {doc.metadata.get('topic')}]:\n{doc.page_content}"
            for doc in docs
        )

        user_data = (
            f"[TRAINING STATUS — GREEN/AMBER/RED FRAMEWORK]:\n"
            f"  Today's status:         {day_status}\n"
            f"  HRV delta (7d):         {hrv_pct*100:+.0f}%\n"
            f"  Readiness (EMA):        {readiness:.0f}/100\n"
            f"  Steps today:            {_safe_fmt(behav.get('steps_today'), fmt=',')}\n"
            f"  Steps 7d avg:           {_safe_fmt(behav.get('avg_steps_7d'), fmt=',')}\n"
            f"  Active calories (7d):   {_safe_fmt(behav.get('avg_active_calories_7d'))}\n"
            f"  Workout frequency (7d): {behav.get('workout_frequency_7d', 'N/A')}\n"
        )
        return f"{user_data}\n\n[RELEVANT ACTIVITY SCIENCE]:\n{knowledge_context}"


def _safe_fmt(val: Any, fmt: str = "") -> str:
    if val is None:
        return "N/A"
    try:
        n = float(val)
        return f"{n:{fmt}.0f}" if fmt == "," else f"{n:.0f}"
    except Exception:
        return str(val)


# ─────────────────────────────────────────────
# HYBRID RETRIEVER  (dense + sparse → RRF)
# ─────────────────────────────────────────────

class HybridRetriever:
    """
    Combines dense (embedding/MMR) retrieval with a lightweight sparse
    (BM25-style term overlap) signal via Reciprocal Rank Fusion (RRF).

    Benefit: embedding retrieval excels at semantic similarity;
    sparse retrieval catches exact keyword matches (metric names, conditions).
    RRF merges both ranked lists without needing score calibration.
    """

    def __init__(self, rag_engine: HealthRAGEngine, k: int = 60):
        self.rag_engine = rag_engine
        self.k = k  # RRF constant

    def retrieve(
        self,
        query: str,
        user_state: Dict[str, Any],
        category_filter: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Document]:
        rich_query = self.rag_engine._query_builder.build(user_state, query, category_filter)

        dense_docs = self.rag_engine.retrieve(rich_query, category_filter, top_k=top_k * 3)
        sparse_docs = self._sparse_retrieve(rich_query, category_filter, top_k=top_k * 3)
        return self._rrf_merge(dense_docs, sparse_docs, top_k=top_k)

    def _sparse_retrieve(
        self,
        query: str,
        category_filter: Optional[str],
        top_k: int,
    ) -> List[Document]:
        """BM25-style sparse retrieval over the knowledge base."""
        query_terms = set(query.lower().split())
        scored = []
        for item in HEALTH_KNOWLEDGE:
            if category_filter and item["category"] != category_filter:
                continue
            content_terms = set(item["content"].lower().split())
            tf_overlap = len(query_terms & content_terms)
            idf_boost  = 1.0 + math.log(1 + item.get("priority_weight", 1.0))
            scored.append((tf_overlap * idf_boost, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            Document(
                page_content=it["content"],
                metadata={"category": it["category"], "topic": it["topic"], "priority": it["priority"]},
            )
            for _, it in scored[:top_k]
        ]

    def _rrf_merge(
        self,
        dense: List[Document],
        sparse: List[Document],
        top_k: int,
    ) -> List[Document]:
        """Reciprocal Rank Fusion of two ranked lists."""
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for rank, doc in enumerate(dense):
            key = doc.page_content[:120]
            scores[key] = scores.get(key, 0) + 1.0 / (self.k + rank + 1)
            doc_map[key] = doc

        for rank, doc in enumerate(sparse):
            key = doc.page_content[:120]
            scores[key] = scores.get(key, 0) + 1.0 / (self.k + rank + 1)
            doc_map[key] = doc

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[k] for k, _ in ranked[:top_k]]


# ─────────────────────────────────────────────
# INSIGHT RERANKER
# ─────────────────────────────────────────────

class InsightReranker:
    """
    Re-ranks retrieved health insights by relevance to the user's current
    physiological state using a two-stage scoring model.

    Stage 1 — Physiological signal scoring (7 signals):
      1. Goal alignment      — matches user's primary goal to document category
      2. Sleep urgency       — boosts sleep docs when sleep debt > 1h
      3. HRV crash           — +boost if HRV < −20% from baseline
      4. Stress level        — stress/breathe docs boosted when stress > 65
      5. Step deficit        — activity docs boosted when avg steps < 7,500
      6. RHR elevation       — cross-category flag when RHR > 5bpm above baseline
      7. Time-of-day         — evening → sleep docs, morning → activity docs

    Stage 2 — Content-query cross-encoder (rerank_with_query):
      Reads the enriched physiological query AND each document's content together.
      Scores term-level overlap so documents that address the specific query
      signals (e.g. "HRV declining", "sleep debt") rank above generic matches.
      Combined: 60% signal score + 40% content-query overlap.
    """

    GOAL_TO_CATEGORY = {
        "sleep_quality":    "sleep",
        "heart_health":     "heart_health",
        "stress_reduction": "stress",
        "fitness":          "activity",
        "longevity":        "longevity",
        "womens_health":    "womens_health",
        "metabolic_health": "metabolic_health",
        "weight_management": "activity",
    }

    PRIORITY_WEIGHTS = {"high": 1.0, "medium": 0.7, "low": 0.4}

    def rerank(
        self,
        user_state: Dict[str, Any],
        candidates: List[Dict[str, Any]],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        scored = [
            {**c, "relevance_score": self._score(c, user_state)}
            for c in candidates
        ]
        return sorted(scored, key=lambda x: x["relevance_score"], reverse=True)[:top_k]

    def rerank_documents(
        self,
        user_state: Dict[str, Any],
        docs: List[Document],
        top_k: int = 5,
    ) -> List[Tuple[Document, float]]:
        """Rerank LangChain Documents by physiological signal score only."""
        physio = user_state.get("physiological", {})
        goal   = user_state.get("goal", {}).get("primary_goal", "sleep_quality")

        scored = []
        for doc in docs:
            cat  = doc.metadata.get("category", "")
            prio = doc.metadata.get("priority", "medium")
            score = self._score_document(cat, prio, physio, goal, user_state)
            scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def rerank_with_query(
        self,
        query: str,
        user_state: Dict[str, Any],
        docs: List[Document],
        top_k: int = 5,
    ) -> List[Tuple[Document, float]]:
        """
        Cross-encoder-style reranking: reads the enriched physiological query
        AND each document's content together to score relevance.

        Unlike rerank_documents (metadata-only), this method computes term-level
        overlap between the query and document text — distinguishing a document
        that contains the right words from one that answers the actual question.

        Combined score: 60% physiological signal + 40% content-query overlap.
        """
        physio = user_state.get("physiological", {})
        goal   = user_state.get("goal", {}).get("primary_goal", "sleep_quality")

        # Enrich the query with physiological state before term matching
        query_builder = PhysiologicalQueryBuilder()
        rich_query = query_builder.build(user_state, query)
        query_terms = set(rich_query.lower().split())

        scored = []
        for doc in docs:
            cat  = doc.metadata.get("category", "")
            prio = doc.metadata.get("priority", "medium")

            # Stage 1: physiological signal score
            signal_score = self._score_document(cat, prio, physio, goal, user_state)

            # Stage 2: content-query overlap (cross-encoder simulation)
            content_terms = set(doc.page_content.lower().split())
            overlap = len(query_terms & content_terms)
            # Normalise: divide by query length so longer queries don't dominate
            content_score = min(1.0, overlap / max(len(query_terms), 1) * 4)

            combined = round(0.60 * signal_score + 0.40 * content_score, 4)
            scored.append((doc, combined))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def _score(self, candidate: Dict, user_state: Dict) -> float:
        physio = user_state.get("physiological", {})
        goal   = user_state.get("goal", {}).get("primary_goal", "")
        cat    = candidate.get("category", "")
        prio   = candidate.get("priority", "medium")
        return self._score_document(cat, prio, physio, goal, user_state)

    def _score_document(
        self,
        category: str,
        priority: str,
        physio: Dict,
        goal: str,
        user_state: Dict,
    ) -> float:
        score = 0.40  # base

        # 1. Goal alignment ──────────────────────────────────────────────────
        target_cat = self.GOAL_TO_CATEGORY.get(goal, "sleep")
        if category == target_cat:
            score += 0.25
        elif category in ("hrv", "heart_health") and target_cat in ("fitness", "longevity"):
            score += 0.10  # partial alignment

        # 2. Urgency signals ─────────────────────────────────────────────────
        sleep_debt  = physio.get("sleep_debt_7d", 0)
        hrv_pct     = physio.get("hrv_pct_change_7d", 0)
        readiness   = physio.get("readiness_ema", 100)
        stress      = physio.get("avg_stress_7d", 30)
        steps       = user_state.get("behavioral", {}).get("avg_steps_7d", 8000)

        if category == "sleep":
            if sleep_debt > 3:   score += 0.25   # high urgency
            elif sleep_debt > 1: score += 0.12

        if category == "hrv":
            if hrv_pct < -0.20:  score += 0.25
            elif hrv_pct < -0.10: score += 0.12

        if category == "stress":
            if readiness < 60:   score += 0.20
            if stress > 65:      score += 0.15

        if category == "activity":
            if steps < 5000:     score += 0.15
            elif steps < 7500:   score += 0.08

        # 6. RHR elevation — cross-category flag (elevated RHR suppresses intensity,
        #    boosts recovery/sleep/stress docs regardless of primary category)
        rhr_delta = physio.get("rhr_delta_from_baseline", 0)
        if rhr_delta > 5:
            if category == "heart_health":
                score += 0.20  # primary signal
            elif category in ("recovery", "stress", "sleep"):
                score += 0.10  # secondary: steer toward recovery content
            elif category == "activity":
                score -= 0.10  # de-prioritise hard activity when RHR is elevated

        # 3. Priority weight ─────────────────────────────────────────────────
        score += self.PRIORITY_WEIGHTS.get(priority, 0.5) * 0.10

        # 4. Time-of-day relevance ───────────────────────────────────────────
        tod = user_state.get("context", {}).get("time_of_day", "")
        if tod in ("evening", "night") and category in ("sleep", "stress", "explore_sleep"):
            score += 0.08
        if tod == "morning" and category in ("activity", "hrv"):
            score += 0.05

        return min(1.0, score)


# ─────────────────────────────────────────────
# SINGLETON INSTANCES
# ─────────────────────────────────────────────

rag_engine = HealthRAGEngine()
hybrid_retriever = HybridRetriever(rag_engine)
reranker = InsightReranker()
