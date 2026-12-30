# MyOura (agentic-health-coach)

Health-coaching platform: LangGraph multi-agent system over wearable (Oura-style) data, with a FastAPI backend, a Streamlit dashboard, a Java web UI and a terminal bot. Wellness information only, never medical advice.

## Commands
- Tests: `.venv/bin/python -m pytest tests -q` (385 tests, ~30 s, no API key needed)
- API: `python main.py api` (:8000) · Streamlit: `python main.py dashboard` (:8501)
- Java UI: `python main.py java` (:8080, starts the API if needed; needs JDK 17+) or `java java-app/src/MyOuraServer.java`
- Bot: `python main.py bot [--user user_002] [--guardrail]` · Sample data: `python main.py data`

## Layout (see README for the full tree)
- `agents/tools/` data-backed tools (`data_store.py` → `health_tools.py`, `sandbox.py`); `agents/health_coach/health_coach_graph.py` registers them in `AGENT_TOOLS`
- `rag/knowledge/` cited knowledge base (`docs/*.md`, `kb.py`); `rag/retrieval/` is the older Chroma/OpenAI RAG
- `app/main.py` + `app/api/insights.py` FastAPI; `java-app/` Java UI (JDK-only, proxies `/api/v1`); `streamlit_app/` standalone dashboard (reads Parquet directly)
- `data/sample/*.parquet` sample users `user_001`–`user_005`

## Rules
1. **Never commit secrets.** `.env`, `.claude/settings.local.json` and `data/chroma_db/` are git-ignored. `.env.example` holds placeholders only. Scan staged diffs for keys before committing.
2. **No hardcoded health numbers in tools.** Tools compute from the user's records via `data_store`, always keyed by `user_id`, and report unknown users instead of inventing data.
3. **Every knowledge-base entry needs a real `source:` citation**; health claims need clinician review before production. Never give diagnosis or medication advice.
4. **Java/Streamlit independence:** Streamlit must not depend on the API or Java; the Java UI depends only on the API. In JS use `textContent`/`el()`, never `innerHTML`.
5. **Sandbox changes** (`agents/tools/sandbox.py`) need matching escape-attempt tests; it is defence in depth, not a security boundary.
6. Tests must not hit external services or write into `data/` (use `tmp_path`/monkeypatch).
7. Don't push to GitHub without being asked. `MyOura_Interview_Deck.pptx` is intentionally untracked.

## Keeping track of updates
Before each commit: add a dated entry to `CHANGELOG.md` (newest first), update the README sections the change touches, and update this file if commands, layout or rules changed. The `/update-tracker` skill (`.claude/skills/update-tracker/`) does this checklist.

## Known gaps (as of 2026-12-29)
No API auth; no conversation memory/checkpointing; safety guard is regex-based; `bot/myoura_bot.py` stress handler still has unsourced claims; dependencies are old (langgraph 0.1.1, gpt-4o, claude-3-sonnet); LangGraph agents not yet exercised against a live LLM in tests.
