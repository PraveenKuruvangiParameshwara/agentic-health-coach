# Changelog

Newest first. Add an entry for every notable change (use `/update-tracker`).

## 2026-12-29
### Added
- Data-backed agent tools (`agents/tools/health_tools.py`, `data_store.py`) replacing hardcoded LangGraph tool output; actions (goal, mindfulness) persist per user under `data/user_state/` (git-ignored).
- `analyze_data` tool: restricted pandas sandbox (`agents/tools/sandbox.py`) with AST validation, subprocess isolation and CPU/memory/time limits.
- Cited knowledge base `rag/knowledge/` (17 entries, TF-IDF search, no API key) and `search_health_knowledge` tool.
- Stress agent implemented (`agents/stress_agent/stress_agent.py`).
- Insight API routes (`app/api/insights.py`): users, summary, timeseries, knowledge search.
- Java web UI (`java-app/`, JDK-only) and `python main.py java`; works independently of Streamlit.
- 24 new tests in `tests/test_agent_tools.py` (suite: 385 passing).
- README: prerequisites, testing, extending, troubleshooting, security notes; `CLAUDE.md`, this changelog and the `update-tracker` skill.
### Changed
- CORS restricted from `*` to the Java UI and Streamlit origins.
- `.gitignore`: runtime state, Java build output, caches, local data stores.
### Security
- Removed a real Databricks token from `.env.example` before first push (rotate it if not already done).

## 2026-12-29 (earlier)
- Initial public commit of the MyOura platform: LangGraph agents, RAG, ML/DL models, FastAPI, Streamlit, terminal bot, evaluation framework.
