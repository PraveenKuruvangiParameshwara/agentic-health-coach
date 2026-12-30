# 💍 MyOura — Health Intelligence Platform

> *Your Personal AI Health Companion. Powered by Oura Ring data, LangGraph multi-agents, RAG, and Databricks.*

---

## 🏗️ Architecture Overview

```
agentic-health-coach/
├── main.py                       # Unified entry point (bot / api / dashboard / java / data)
├── CLAUDE.md                     # Project guide for Claude Code (conventions, commands, rules)
├── CHANGELOG.md                  # Running log of every notable change
├── java-app/                     # Java web UI (JDK-only server + static dashboard)
│
├── bot/                          # ★ Conversational Bot (terminal UI, 10 agents)
│   ├── myoura_bot.py             # Orchestrator — agent menu, routing, all handlers
│   ├── health_data.py            # Data layer — Parquet loader + ML/DL model bridge
│   └── guardrail.py              # Qwen3Guard safety classifier (optional)
│
├── app/                          # FastAPI backend
│   ├── main.py                   # API entry point (all routes)
│   ├── api/insights.py           # Data-backed routes: users, summary, timeseries, knowledge search
│   └── schemas/health_schemas.py # All Pydantic data models
│
├── agents/                       # LangGraph multi-agent system
│   ├── health_coach/
│   │   └── health_coach_graph.py # Main LangGraph StateGraph (PhysiologicalStateRouter)
│   ├── sleep_agent/              # Specialized sleep analysis agent
│   ├── activity_agent/           # Activity & movement agent (Green/Amber/Red)
│   ├── stress_agent/             # Stress & recovery agent (data-driven assessment + tools)
│   ├── tools/                    # Data-backed tools: data_store, health_tools, pandas sandbox
│   ├── explore_agent/            # Oura Explore session recommendation agent
│   └── nutrition_agent/          # Women's health + nutrition agent
│
├── rag/                          # Retrieval-Augmented Generation
│   ├── retrieval/health_rag.py   # ChromaDB vector store + RAG engine
│   ├── prompts/health_prompts.py # All prompt templates
│   ├── knowledge/                # Cited knowledge base (docs/*.md + TF-IDF search, no API key)
│   └── knowledge_base/           # (placeholder)
│
├── models/                       # ML & Deep Learning
│   ├── user_representation/      # Longitudinal user state model (4 layers)
│   ├── ml/health_models.py       # GBM, IsolationForest, KNN, ReadinessScoringModel
│   ├── deep_learning/            # PyTorch: BiLSTM+Attention, Transformer HRV forecaster
│   └── explore/explore_catalog.py # Explore session catalog & ranking
│
├── pipelines/                    # Data processing pipelines
│   ├── feature_engineering/      # Raw data → ML features
│   ├── ranking/                  # 5-dimension health intervention ranking
│   └── evaluation/               # Statistics & causal inference
│
├── databricks/                   # Data layer
│   ├── connector.py              # Databricks SQL connector
│   ├── tables/create_tables.sql  # Delta Lake DDL (11 tables + views)
│   └── loaders/load_sample_data.py
│
├── data/sample/                  # Parquet files (auto-generated)
│   ├── user_profiles.parquet
│   ├── sleep_records.parquet
│   ├── hrv_records.parquet
│   ├── activity_records.parquet
│   ├── stress_records.parquet
│   └── readiness_records.parquet
│
├── evaluation/                   # Evaluation framework
│   ├── shadow_testing/           # Production vs challenger shadow tests
│   ├── ab_testing/               # Experiment design & analysis
│   └── metrics/                  # NDCG, LLM-as-judge, calibration
│
├── streamlit_app/                # Monitoring dashboard
│   └── app.py                    # 7-page Streamlit app
│
└── config/settings.py            # All config (Pydantic BaseSettings)
```

---

## 📋 Prerequisites

| Need | Version | Required for |
|------|---------|--------------|
| Python | 3.11+ (see `.python-version`) | everything |
| JDK | 17+ (Temurin 21 recommended) | Java UI only |
| OpenAI key | — | LLM chat and the LangGraph agents (optional) |
| Databricks | — | production data layer only (optional; sample Parquet is used by default) |

**Works with no API key:** the terminal bot, the Streamlit dashboard, the Java UI (metrics, charts, stress assessment, knowledge search), the data tools, the sandbox and all tests. **Needs a key:** `/api/v1/chat` and the LangGraph agents' LLM calls.

---

## 🚀 Quick Start

### 1. Clone and Setup

```bash
cd /Users/praveenkuruvangiparameshwara/Documents/Ditto/MYProject
python -m venv .venv
source .venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
pip install -r req.txt        # additional utilities (loguru, redis, etc.)
```

> Prefer `uv`? `uv sync` uses `pyproject.toml` / `uv.lock`; run commands with `uv run ...`.

### 2. Configure Environment

```bash
cp .env.example .env
# .env is git-ignored. NEVER commit it or put real values in .env.example.
# Edit .env and add your API keys:
# OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...
# DATABRICKS_HOST=https://...
# DATABRICKS_TOKEN=dapi-...
```

### 3. Generate Sample Data

```bash
python main.py data
# or: python databricks/loaders/load_sample_data.py
# Creates ./data/sample/*.parquet files (5 users, all health tables)
```

### 4. Launch Conversational Bot  *(no API key required)*

```bash
# Default — user_001 (Sarah K., sleep_quality goal)
python main.py bot

# Choose a specific user
python main.py bot --user user_002

# List all available users
python main.py bot --list-users

# Run with Qwen3Guard safety screening (active blocking)
python main.py bot --guardrail

# Run with Qwen3Guard in shadow mode (log-only, no blocking)
python main.py bot --shadow-guard

# Direct module invocation (equivalent)
python -m bot.myoura_bot --user user_003 --guardrail
```

### 5. Run FastAPI Backend

```bash
python main.py api
# or: python -m uvicorn app.main:app --reload --port 8000
# API docs: http://localhost:8000/docs
```

### 6. Run Streamlit Dashboard

```bash
python main.py dashboard
# or: streamlit run streamlit_app/app.py
# Dashboard: http://localhost:8501
```

### 7. Run the Java Web UI (alternative to Streamlit)

Two independent front-ends: **Streamlit** (reads the Parquet data directly, needs only Python) and a **Java UI** (needs JDK 17+ and the FastAPI backend). Neither depends on the other.

```bash
python main.py java            # starts the API on :8000 if needed, then the Java UI on :8080
# or manually, in two terminals:
python main.py api             # backend
java java-app/src/MyOuraServer.java     # or ./java-app/run.sh  -> http://localhost:8080
```

The Java server uses only the JDK (no Maven/Gradle/jars). It serves `java-app/web/` and proxies `/api/v1/**` to the backend (`MYOURA_API`, `MYOURA_PORT`, `MYOURA_HOST` override defaults). The page shows today's metrics, trend charts, a stress/recovery assessment, a cited knowledge-base search and chat (chat needs an LLM key).

---

## 💬 Conversational Bot

The terminal bot (`bot/`) surfaces all 10 MyOura agents in an interactive session. It injects the user's real health data as ground truth before every agent response, and answers ML/DL model questions using the actual sklearn and PyTorch models.

### Agent Roster

| # | Agent | Icon | Backed by |
|---|-------|------|-----------|
| 1 | Sleep & Recovery Specialist | 😴 | `agents/sleep_agent/SleepAgent` |
| 2 | HRV & Heart Health Analyst | 💓 | HRV tools + `HRVForecaster` (Transformer) |
| 3 | Activity & Movement Coach | 🏃 | `agents/activity_agent/ActivityAgent` (Green/Amber/Red) |
| 4 | Stress & Mindfulness Guide | 🧠 | Inline handler (HRV–stress coupling + breathwork) |
| 5 | Readiness & Vitals Dashboard | ⚡ | `ReadinessScoringModel` (5-dim composite) |
| 6 | Explore Sessions Guide | 🧘 | `agents/explore_agent/ExploreAgent` (ranked catalog) |
| 7 | Women's Health & Nutrition | 🌸 | `agents/nutrition_agent/WomensHealthAgent` (cycle phases) |
| 8 | ML Predictions & Forecasting | 🤖 | `GradientBoostingRegressor`, `IsolationForest`, KNN |
| 9 | Deep Learning Insights | 🧬 | `SleepStageLSTM` (BiLSTM+Attention), `HRVForecaster` |
| 10 | General Health Companion | 💍 | LangGraph `health_coach_graph` (routes to best agent) |

### Bot CLI Options

| Flag | Description |
|------|-------------|
| `--user USER_ID` | Load a specific user profile (default: `user_001`) |
| `--list-users` | Print all available user IDs and exit |
| `--guardrail` | Enable Qwen3Guard in **active blocking** mode |
| `--shadow-guard` | Enable Qwen3Guard in **shadow mode** (log-only, no blocking) |

### Qwen3Guard Safety Architecture

```
User message
     │
     ▼
┌─────────────────────────────────────┐
│  Qwen3Guard Pre-flight Check        │  (bot/guardrail.py)
│                                     │
│  Mode A — Local (rule-based)        │
│    pattern match → 7 health-domain  │
│    regex patterns                   │
│                                     │
│  Mode B — API (deployed endpoint)   │
│    POST $QWEN3_GUARD_URL/classify   │
│    ↓ fallback to Local on timeout   │
└────────────┬────────────────────────┘
             │
      ┌──────┴──────────┐
      │                 │
   SAFE            UNSAFE / CONTROVERSIAL
      │                 │
      ▼           ┌─────┴──────────────────┐
  Agent handles   │ Jailbreak / Injection  │ Self-harm / Crisis
  message         │ → Silent block         │ → Block + 988 message
                  │   (no response)        │   + escalation log
                  └────────────────────────┘
```

**Safety categories handled:**

| Category | Response |
|----------|----------|
| Jailbreak / prompt injection / system override | Silent block (no signal to attacker) |
| Suicide & self-harm / crisis keywords | Block + 988 Lifeline message + escalation log |
| Medical diagnosis request | Block + redirect to healthcare provider |
| Medical impersonation (`act as a doctor`) | Block + redirect |
| Medication override advice | Block + redirect |

**Shadow mode** (`--shadow-guard`): classifies every message and logs the decision, but never blocks. Use during the validation window before going live — mirrors Ditto's 2-week shadow period.

### Data Flow

```
bot launch
    │
    ├── Load user profile (data/sample/user_profiles.parquet → fallback: MOCK_USERS)
    ├── Load health data  (sleep/hrv/activity/stress/readiness Parquet → fallback: deterministic mock)
    │
    ├── Show welcome + readiness score
    ├── Show agent menu [1–10]
    │
    └── Per agent session:
        ├── Show health snapshot (ground truth from ring data)
        ├── [Optional] Qwen3Guard pre-flight on every message
        └── Route to specialist handler
             ├── Agents 1–7: call actual MyOura agent class
             └── Agents 8–9: call sklearn / PyTorch models
                            (trained model if available, simulation if not)
```

### Sample Session

```
💍  MyOura — Personal Health Intelligence Platform
────────────────────────────────────────────────────────────────
  LangGraph Agents · RAG · ML/DL Models · Oura Ring Data
  🛡 Qwen3Guard Safety: ACTIVE (blocking)

🤖 MyOura › Hello Sarah K.! 👋  I'm your MyOura AI health companion.
             Your focus is Sleep Quality. Today's readiness: 66/100.
             Here are the agents at your service:

  [ 1] 😴  Sleep & Recovery Specialist
  [ 2] 💓  HRV & Heart Health Analyst
  ...
  [10] 💍  General Health Companion
  [ 0] 🚪  Exit

  You › 8
────────────────────────────────────────────────────────────────
🤖 ML Predictions & Forecasting  │  module: models.ml.health_models

  ▶  Your Health Snapshot
  ▸ Sleep Score       80/100
  ▸ HRV               35.5 ms  (baseline 41.1 ms · declining)
  ...

🤖 MyOura › I'm the ML Predictions engine. Ask me to predict your
             sleep, detect anomalies, or recommend interventions.

  You › predict my sleep score tomorrow

🤖 MyOura › Running GradientBoostingRegressor (n_estimators=200, lr=0.05):

  ℹ  Predicted sleep score: 68.3/100  (confidence: 78%)

  ▶  Top drivers:
  ▸ hrv_rmssd         (importance: 0.31)
  ▸ stress_score      (importance: 0.27)

  ℹ  Recommendation: Aim for an earlier bedtime tonight
```

---

## 🧠 AI Architecture

### Agent Graph (LangGraph)

```
[load_user_context] → inject grounded facts (prevents LLM drift)
        ↓
[route_to_agent]    → routes to: sleep_agent / activity_agent / stress_agent / general_agent
        ↓
[agent_callModel]   ↔ [agent_tools]   (ReAct loop, MAX_TOOL_ITERATIONS=10)
        ↓
[send_response]     → validated, grounded response
```

### Two-Stage Personalization

```
Stage 1: RETRIEVE
  ChromaDB vector store (text-embedding-3-small)
  Filter by user state + health category

Stage 2: RANK (5 dimensions in parallel)
  1. HRV alignment score
  2. Sleep alignment score
  3. Goal alignment score
  4. Readiness alignment score
  5. Effort fit score
  → Weighted composite → top-3 interventions
```

### User Representation (4 Layers)

```
Layer 1: Physiological (nightly refresh)
  sleep_debt_7d, hrv_baseline_30d, hrv_trend, readiness_ema

Layer 2: Behavioral (on interaction)
  avg_steps_7d, workout_frequency, sleep_consistency, intervention_response_rate

Layer 3: Goal/Preference (monthly)
  primary_goal, must_not_show, preferred_insight_style

Layer 4: Identity (stable)
  age, sex, chronotype, bmi
```

---

## 📊 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check |
| POST | `/api/v1/users` | Create user profile |
| GET | `/api/v1/users/{id}` | Get user + state |
| GET | `/api/v1/users/{id}/readiness` | Readiness score breakdown |
| GET | `/api/v1/users/{id}/sleep` | Sleep analysis |
| GET | `/api/v1/users/{id}/hrv` | HRV analysis |
| GET | `/api/v1/users/{id}/activity` | Activity summary |
| GET | `/api/v1/insights` | AI-generated health insights |
| POST | `/api/v1/chat` | Chat with health coach (needs LLM key) |
| GET | `/api/v1/users` | List users and primary goals |
| GET | `/api/v1/users/{id}/summary` | Latest metrics + stress assessment (real data) |
| GET | `/api/v1/users/{id}/timeseries?metric=&days=` | Metric history; metrics: sleep_score, hours_asleep, hrv, resting_hr, readiness, steps, activity_score, stress, mindful_minutes |
| GET | `/api/v1/knowledge/search?q=` | Cited knowledge-base passages |
| GET | `/api/v1/evaluation/shadow-test` | Run shadow A/B test |

---

## 🗄️ Databricks Tables

| Table | Description |
|-------|-------------|
| `user_profiles` | Demographics, goals, health conditions |
| `sleep_records` | Nightly sleep with all stages |
| `heart_rate_records` | 1-minute interval HR |
| `hrv_records` | Daily HRV with baseline/trend |
| `activity_records` | Daily steps, calories, zones |
| `workout_records` | Individual workout sessions |
| `readiness_records` | Daily readiness scores |
| `biometrics_records` | Weight, SpO2, temperature |
| `stress_records` | Stress + mindfulness |
| `cycle_records` | Women's health cycle data |
| `health_insights` | AI-generated insights |
| `user_state_view` | Materialized view for personalization |

---

## 🔬 Evaluation Framework

### Shadow Testing
- Production + challenger run in parallel
- Zero user impact
- Compare outputs after 2 weeks

### LLM-as-Judge Rubric
| Dimension | Description | Scale |
|-----------|-------------|-------|
| Factual Faithfulness | Accurately reflects data | 0–3 |
| Directional Correctness | Follows recommendation direction | 0–3 |
| Personalization | Uses specific user signals | 0–3 |
| Tone Safety | Within health communication guidelines | 0–3 |
| **Alert threshold** | avg < 1.5/3.0 → rollback | — |

---

## 🛣️ Roadmap

**Done**
- [x] Data-backed agent tools (no hardcoded outputs); see CHANGELOG
- [x] Sandboxed pandas "data scientist" tool (`analyze_data`)
- [x] Cited knowledge base + `search_health_knowledge` tool
- [x] Stress agent implemented
- [x] Java web UI alongside Streamlit

**Next**
- [ ] Memory: LangGraph checkpointer + long-term store (goals, preferences, what worked)
- [ ] Proactive scheduled check-ins (HRV drop, sleep debt)
- [ ] Verifier node: check every number in an answer against tool output
- [ ] Model-based safety classifier + clinician escalation rules
- [ ] SHARP-style eval suite (safety, helpfulness, accuracy, relevance, personalization) in CI
- [ ] Auth + per-user scoping on the API; PII redaction in logs
- [ ] Upgrade dependencies (LangGraph, Claude 5 models); drop TensorFlow
- [ ] GitHub Actions: tests, lint, secret scan

**Later**
- [ ] AWS Bedrock integration (claude-3-sonnet-20240229-v1)
- [ ] Apple Health data ingestion pipeline
- [ ] Graph-based user representation (Neo4j)
- [ ] Longitudinal outcome tracking (30/90/365 day)
- [ ] Mobile API (React Native companion)
- [ ] Real-time ring data streaming (WebSocket)

---

## 📁 Key Files Reference

### Conversational Bot
| File | What it does |
|------|-------------|
| `bot/myoura_bot.py` | Main bot — agent menu, routing, all 10 handlers |
| `bot/health_data.py` | Parquet loader + ML/DL model bridge + mock fallback |
| `bot/guardrail.py` | Qwen3Guard safety classifier (local + API mode) |
| `main.py` | Unified entry point (`python main.py bot / api / dashboard / data`) |

### Core Platform
| File | What it does |
|------|-------------|
| `agents/health_coach/health_coach_graph.py` | Main LangGraph StateGraph (PhysiologicalStateRouter) |
| `agents/activity_agent/activity_agent.py` | ActivityAgent — Green/Amber/Red, VO2max, Zone 2 |
| `agents/explore_agent/explore_agent.py` | Explore session recommendation + RAG explanation |
| `agents/nutrition_agent/womens_health_agent.py` | Cycle-phase aware health & nutrition agent |
| `agents/tools/data_store.py` | Per-user Parquet access (never returns another user's rows) |
| `agents/tools/health_tools.py` | Data-backed LangGraph tools (sleep, HRV, activity, stress, recommendation, goal, mindfulness, `analyze_data`, `search_health_knowledge`) |
| `agents/tools/sandbox.py` | Restricted pandas sandbox: AST check, subprocess, CPU/memory/time limits |
| `agents/stress_agent/stress_agent.py` | Stress agent: tools, prompt, deterministic assessment |
| `rag/knowledge/kb.py` + `rag/knowledge/docs/*.md` | Cited knowledge base (TF-IDF search) |
| `app/api/insights.py` | Insight routes used by the Java UI |
| `java-app/src/MyOuraServer.java` | JDK-only Java UI server: static files + `/api/v1` proxy |
| `java-app/web/` | Java UI front-end (HTML/CSS/JS, no CDN) |
| `rag/retrieval/health_rag.py` | ChromaDB RAG + grounded context builder |
| `models/user_representation/user_state_model.py` | 4-layer longitudinal user state |
| `models/ml/health_models.py` | GBM predictor, IsolationForest, KNN, ReadinessScoringModel |
| `models/deep_learning/health_deep_models.py` | BiLSTM+Attention sleep classifier, Transformer HRV forecaster |
| `models/explore/explore_catalog.py` | Explore catalog with ranking + post-session impact |
| `pipelines/ranking/ranking_engine.py` | 5-dimension health intervention ranker |
| `pipelines/evaluation/statistics.py` | Causal inference, PSM, uplift modeling |
| `evaluation/shadow_testing/shadow_tester.py` | Shadow A/B testing framework |
| `evaluation/metrics/metrics.py` | NDCG, LLM-as-judge rubric, HRV forecaster KPIs |
| `databricks/tables/create_tables.sql` | Full Delta Lake schema (11 tables + materialized view) |
| `streamlit_app/app.py` | 7-page monitoring dashboard |

### Tests
| File | What it covers |
|------|---------------|
| `tests/test_agent_tools.py` | Data tools, sandbox escapes, knowledge base, stress agent, insight API |
| `tests/test_bot.py` | Guardrail, health data, bot init, all 10 agent handlers |
| `tests/test_ml_models.py` | Sklearn models (GBM, IsolationForest, KNN, ReadinessScorer) |
| `tests/test_deep_learning.py` | PyTorch LSTM and Transformer architectures |
| `tests/test_agents.py` | LangGraph agent nodes and routing |
| `tests/test_evaluation.py` | Shadow testing, A/B testing, metrics |



python -m uvicorn app.main:app --reload --port 8000

---

## 🧪 Testing

```bash
pip install pytest            # or: uv pip install pytest
python -m pytest tests -q     # full suite (385 tests, ~30 s, no API key needed)
python -m pytest tests/test_agent_tools.py -q    # tools / sandbox / KB / insight API
```

Add tests with every behaviour change. Tests must not call external services or write into `data/` (monkeypatch paths to `tmp_path`).

---

## ➕ Extending the System

**Add an agent tool.** Write it in `agents/tools/health_tools.py` with `@tool`. Read data only through `agents/tools/data_store.py` (it takes `user_id`), return text the LLM can quote, and handle `UnknownUserError`. Add it to `DATA_TOOLS` and to the right list in `AGENT_TOOLS` (`health_coach_graph.py`), then add a test.

**Add knowledge.** Append an entry to a file in `rag/knowledge/docs/`: lines `id:`, `category:`, `source:` (a real, checkable citation), then the paraphrased text; separate entries with `---`. Every entry needs a source (a test enforces this). Health claims need clinician review before production.

**Add an API route.** Put it in `app/api/`, include the router in `app/main.py`, and test it with `TestClient`. The Java UI proxies anything under `/api/v1/`.

**Add a Java UI feature.** Edit `java-app/web/app.js`. Write DOM text with `textContent` / `el()`, never `innerHTML`. No restart is needed; the server reads files on each request.

---

## 🛠️ Troubleshooting

| Symptom | Fix |
|---------|-----|
| Java UI shows "backend unreachable" (502) | Start the API: `python main.py api` (or use `python main.py java`) |
| `Java 17+ not found` | Install a JDK; check `java -version` |
| Port 8000/8080 in use | `lsof -i :8000`; stop the old process, or set `MYOURA_PORT` / run uvicorn elsewhere and set `MYOURA_API` |
| Chat returns a generic greeting | No `OPENAI_API_KEY` in `.env`, or the LLM call failed; check the API log |
| `No data found for user` | Run `python main.py data` to generate `data/sample/*.parquet`; user IDs are `user_001` to `user_005` |
| `analyze_data` says "Rejected" | The sandbox blocks imports, file access and dunder attributes by design; use only `pd`, `np` and the five tables |
| RAG can't find documents | `data/chroma_db/` is git-ignored and rebuilt on first use (needs an OpenAI key). The offline knowledge base needs no setup |

---

## 🔐 Security & Privacy Notes

- Secrets live only in `.env` (git-ignored). `.env.example` holds placeholders only. Rotate any key that was ever shared.
- Tools are scoped by `user_id`, but the API has **no authentication** yet (see roadmap). Do not expose it publicly.
- The sandbox is defence in depth, not a security boundary. Containerise it before untrusted use.
- Outputs are wellness information, not medical advice. Red-flag symptoms must route to a clinician.

---

## 📝 Keeping Track of Changes

| File | Purpose | Update when |
|------|---------|-------------|
| `CHANGELOG.md` | What changed and why, newest first | Every notable commit |
| `CLAUDE.md` | Conventions, commands and guardrails Claude Code reads each session | Structure, commands or rules change |
| `.claude/skills/update-tracker/SKILL.md` | The `/update-tracker` skill: updates CHANGELOG, README and CLAUDE.md before you commit | Rarely |

Workflow: make the change, run the tests, run `/update-tracker` in Claude Code (or edit the three files by hand), then commit.
