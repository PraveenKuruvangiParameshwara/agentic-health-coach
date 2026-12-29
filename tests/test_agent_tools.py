"""Tests for data-backed agent tools, the pandas sandbox, the cited KB and the stress agent."""
import pytest

from agents.tools import data_store as ds
from agents.tools import health_tools as ht
from agents.tools.sandbox import run_sandboxed_analysis, validate_code
from agents.stress_agent.stress_agent import analyze_stress
from rag.knowledge.kb import load_entries, search

USERS = ds.list_users()


def test_known_users_exist():
    assert "user_001" in USERS


def test_tools_differ_per_user_not_hardcoded():
    a = ht.get_sleep_analysis.invoke({"user_id": USERS[0]})
    b = ht.get_sleep_analysis.invoke({"user_id": USERS[1]})
    assert a != b
    assert USERS[0] in a and USERS[1] in b


@pytest.mark.parametrize("tool", [ht.get_sleep_analysis, ht.get_hrv_analysis,
                                  ht.get_activity_summary, ht.get_stress_and_readiness])
def test_unknown_user_is_reported_not_invented(tool):
    assert "No data found" in tool.invoke({"user_id": "nobody"})


def test_user_data_isolation():
    df = ds.get_table("user_001", "sleep")
    assert set(df["user_id"]) == {"user_001"}


def test_log_mindfulness_validates_and_persists(tmp_path, monkeypatch):
    monkeypatch.setattr(ht, "STATE_DIR", tmp_path)
    assert "between 0 and 240" in ht.log_mindfulness_session.invoke({"user_id": "user_001", "minutes": 500})
    out = ht.log_mindfulness_session.invoke({"user_id": "user_001", "minutes": 10})
    assert "Logged 10 min" in out
    assert (tmp_path / "user_001.jsonl").exists()


# ── sandbox ──
def test_sandbox_computes_answer():
    out = run_sandboxed_analysis("user_001", "result = round(float(sleep['sleep_score'].mean()), 1)")
    expected = round(float(ds.get_table("user_001", "sleep")["sleep_score"].mean()), 1)
    assert float(out) == pytest.approx(expected)


def test_sandbox_only_sees_own_user():
    out = run_sandboxed_analysis("user_001", "result = sorted(sleep['user_id'].unique().tolist())")
    assert "user_001" in out and "user_002" not in out


@pytest.mark.parametrize("code", [
    "import os\nresult = 1",
    "result = open('/etc/passwd').read()",
    "result = ().__class__.__bases__",
    "result = pd.read_csv('x.csv')",
    "result = __import__('os').listdir('.')",
    "result = getattr(sleep, 'values')",
])
def test_sandbox_rejects_dangerous_code(code):
    assert run_sandboxed_analysis("user_001", code).startswith("Rejected")


def test_sandbox_requires_result_and_times_out():
    assert "result" in run_sandboxed_analysis("user_001", "x = 1")
    assert "timed out" in run_sandboxed_analysis("user_001", "while True:\n    pass").lower()


def test_validate_code_length():
    with pytest.raises(ValueError):
        validate_code("x=1\n" * 5000)


# ── knowledge base ──
def test_every_kb_entry_has_citation_and_text():
    entries = load_entries()
    assert len(entries) >= 15
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    for e in entries:
        assert e["source"] and e["text"]


def test_kb_retrieval_relevance_and_filter():
    assert search("how many hours of sleep do adults need")[0]["id"] == "sleep-duration"
    assert all(h["category"] == "stress" for h in search("breathing", category="stress"))
    assert search("chest pain")[0]["category"] == "safety"
    assert search("zzzz qqqq") == []


def test_kb_tool_returns_sources():
    assert "Source:" in ht.search_health_knowledge.invoke({"query": "HRV baseline"})


# ── stress agent ──
def test_stress_agent_assessment():
    r = analyze_stress("user_001")
    assert r["level"] in {"low", "moderate", "high"}
    assert r["mindful_gap_min"] >= 0 and r["action"]


def test_graph_registry_uses_real_tools():
    from agents.health_coach.health_coach_graph import AGENT_TOOLS
    names = {t.name for t in AGENT_TOOLS["stress_agent"]}
    assert {"analyze_data", "search_health_knowledge"} <= names


# ── insight API (used by the Java UI) ──
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def test_api_users_and_summary(client):
    users = client.get("/api/v1/users").json()["users"]
    assert {u["user_id"] for u in users} >= {"user_001"}
    s = client.get("/api/v1/users/user_001/summary").json()
    assert s["stress_assessment"]["level"] in {"low", "moderate", "high"}
    assert 0 <= s["readiness"] <= 100


def test_api_timeseries_and_validation(client):
    pts = client.get("/api/v1/users/user_001/timeseries?metric=hrv&days=14").json()["points"]
    assert len(pts) == 14
    assert client.get("/api/v1/users/user_001/timeseries?metric=bogus").status_code == 400
    assert client.get("/api/v1/users/nobody/summary").status_code == 404
    assert client.get("/api/v1/users/user_001/timeseries?days=1").status_code == 422


def test_api_knowledge_search(client):
    r = client.get("/api/v1/knowledge/search", params={"q": "alcohol and sleep"}).json()["results"]
    assert r[0]["id"] == "sleep-alcohol" and r[0]["source"]
