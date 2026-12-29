"""
MyOura - Data-backed insight routes used by the Java web UI (and any other client).

Pure data/analytics: no LLM and no API key required. All values are computed
from the user's own records via agents.tools.data_store.
"""
from fastapi import APIRouter, HTTPException, Query

from agents.tools import data_store as ds
from agents.stress_agent.stress_agent import analyze_stress
from rag.knowledge.kb import search

router = APIRouter(prefix="/api/v1", tags=["Insights"])

# metric key -> (table, column)
METRICS = {
    "sleep_score": ("sleep", "sleep_score"),
    "hours_asleep": ("sleep", "time_asleep_minutes"),
    "hrv": ("hrv", "hrv_rmssd"),
    "resting_hr": ("readiness", "resting_heart_rate"),
    "readiness": ("readiness", "readiness_score"),
    "steps": ("activity", "steps"),
    "activity_score": ("activity", "activity_score"),
    "stress": ("stress", "stress_score"),
    "mindful_minutes": ("stress", "mindful_minutes"),
}


def _user_or_404(user_id: str) -> dict:
    try:
        return ds.get_profile(user_id)
    except ds.UnknownUserError:
        raise HTTPException(status_code=404, detail=f"Unknown user '{user_id}'")


@router.get("/users")
def list_users():
    out = []
    for uid in ds.list_users():
        p = ds.get_profile(uid)
        out.append({"user_id": uid, "primary_goal": str(p.get("primary_goal", ""))})
    return {"users": out}


@router.get("/users/{user_id}/summary")
def user_summary(user_id: str):
    profile = _user_or_404(user_id)
    f = ds.user_frames(user_id)
    sl, hrv, ac, st, rd = (f[k].iloc[-1] for k in ("sleep", "hrv", "activity", "stress", "readiness"))
    return {
        "user_id": user_id,
        "primary_goal": str(profile.get("primary_goal", "")),
        "as_of": f["sleep"]["date"].iloc[-1].strftime("%Y-%m-%d"),
        "readiness": round(float(rd["readiness_score"])),
        "sleep_score": round(float(sl["sleep_score"])),
        "hours_asleep": round(float(sl["time_asleep_minutes"]) / 60, 1),
        "hrv_ms": round(float(hrv["hrv_rmssd"]), 1),
        "resting_hr": round(float(rd["resting_heart_rate"])),
        "steps": int(ac["steps"]),
        "stress": round(float(st["stress_score"])),
        "stress_assessment": analyze_stress(user_id),
    }


@router.get("/users/{user_id}/timeseries")
def timeseries(user_id: str, metric: str = Query("sleep_score"), days: int = Query(30, ge=7, le=365)):
    _user_or_404(user_id)
    if metric not in METRICS:
        raise HTTPException(status_code=400, detail=f"metric must be one of {sorted(METRICS)}")
    table, col = METRICS[metric]
    df = ds.get_table(user_id, table, days=days)
    vals = df[col].astype(float)
    if metric == "hours_asleep":
        vals = vals / 60
    return {
        "user_id": user_id, "metric": metric,
        "points": [{"date": d.strftime("%Y-%m-%d"), "value": round(float(v), 2)} for d, v in zip(df["date"], vals)],
    }


@router.get("/knowledge/search")
def knowledge_search(q: str = Query(..., min_length=2, max_length=200), category: str = "", k: int = Query(3, ge=1, le=10)):
    hits = search(q, category=category or None, k=k)
    return {"query": q, "results": [{"id": h["id"], "category": h["category"], "text": h["text"],
                                      "source": h["source"], "score": round(h["score"], 3)} for h in hits]}
