"""
MyOura - Evaluation Metrics & KPI Framework
Tracks retrieval quality, ranking calibration, LLM intent preservation,
HRV Forecaster accuracy, and Explore Ranker business KPIs.
"""
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime
from dataclasses import dataclass, field


# ─────────────────────────────────────────────
# SYSTEM-LEVEL METRICS SNAPSHOT
# ─────────────────────────────────────────────

@dataclass
class SystemMetrics:
    """Snapshot of all system quality metrics"""
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    # Retrieval
    retrieval_recall_at_10: float = 0.0
    retrieval_ndcg: float = 0.0
    # Ranking
    ranking_calibration: float = 0.0
    # LLM Evaluation
    llm_faithfulness_avg: float = 0.0
    llm_personalization_avg: float = 0.0
    llm_tone_safety_avg: float = 0.0
    llm_pass_rate: float = 0.0
    # Performance
    avg_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    # Business
    insight_engagement_rate: float = 0.0
    behavior_change_rate_7d: float = 0.0


# ─────────────────────────────────────────────
# RETRIEVAL METRICS
# ─────────────────────────────────────────────

def compute_ndcg(relevance_scores: List[float], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain for retrieval quality"""
    if not relevance_scores:
        return 0.0
    scores = np.array(relevance_scores[:k], dtype=float)
    dcg = scores[0] + sum(s / np.log2(i + 2) for i, s in enumerate(scores[1:]))
    ideal = sorted(scores, reverse=True)
    idcg = ideal[0] + sum(s / np.log2(i + 2) for i, s in enumerate(ideal[1:])) if len(ideal) > 1 else ideal[0]
    return round(float(dcg / max(idcg, 1e-8)), 4)


def compute_ranking_calibration(predicted: List[float], actual: List[float]) -> Dict:
    """Check if ranking scores predict real outcomes"""
    from scipy.stats import spearmanr
    if len(predicted) < 3:
        return {"spearman_rho": 0.0, "p_value": 1.0}
    rho, p = spearmanr(predicted, actual)
    return {"spearman_rho": round(float(rho), 3), "p_value": round(float(p), 4)}


# ─────────────────────────────────────────────
# HRV FORECASTER KPIs
# ─────────────────────────────────────────────

@dataclass
class HRVForecasterKPIs:
    """
    KPIs for the Transformer-based HRV Forecaster.

    Primary accuracy metrics:
      mae_ms            — Mean Absolute Error in milliseconds (target < 5ms)
      rmse_ms           — Root Mean Squared Error in ms (penalises large misses)
      mape_pct          — Mean Absolute Percentage Error (target < 10%)

    Actionability metrics (most important for a health app):
      directional_accuracy  — % of days where predicted trend direction (up/down) is correct
                              This is what drives "train today vs rest" decisions. Target > 75%
      within_5ms_band_pct   — % of predictions within ±5ms of actual (clinically acceptable band)
      early_warning_lead_days — avg days before a real HRV drop that the model first signals a decline

    Calibration:
      pearson_r         — correlation between predicted and actual HRV series
      rank_correlation  — Spearman ρ across a batch of users

    Drift detection:
      baseline_mae_ms   — MAE on a fixed held-out validation set (alerts if current > baseline * 1.2)
      drift_flag        — True if performance has degraded beyond threshold
    """
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    # Accuracy
    mae_ms: float = 0.0
    rmse_ms: float = 0.0
    mape_pct: float = 0.0
    # Actionability
    directional_accuracy: float = 0.0
    within_5ms_band_pct: float = 0.0
    early_warning_lead_days: float = 0.0
    # Calibration
    pearson_r: float = 0.0
    rank_correlation: float = 0.0
    # Drift
    baseline_mae_ms: float = 4.5       # production baseline; update after each release
    drift_flag: bool = False
    n_samples: int = 0

    @property
    def thresholds(self) -> Dict[str, Any]:
        return {
            "mae_ms":               {"target": 5.0,  "alert": 8.0,  "unit": "ms"},
            "rmse_ms":              {"target": 7.0,  "alert": 11.0, "unit": "ms"},
            "mape_pct":             {"target": 10.0, "alert": 15.0, "unit": "%"},
            "directional_accuracy": {"target": 0.75, "alert": 0.60, "unit": "ratio"},
            "within_5ms_band_pct":  {"target": 0.70, "alert": 0.55, "unit": "ratio"},
            "pearson_r":            {"target": 0.80, "alert": 0.65, "unit": "ratio"},
        }

    def alerts(self) -> List[str]:
        issues = []
        t = self.thresholds
        if self.mae_ms > t["mae_ms"]["alert"]:
            issues.append(f"⚠️ MAE {self.mae_ms:.1f}ms exceeds alert threshold {t['mae_ms']['alert']}ms")
        if self.directional_accuracy < t["directional_accuracy"]["alert"]:
            issues.append(f"⚠️ Directional accuracy {self.directional_accuracy:.0%} below {t['directional_accuracy']['alert']:.0%}")
        if self.drift_flag:
            issues.append(f"⚠️ Model drift detected — current MAE {self.mae_ms:.1f}ms vs baseline {self.baseline_mae_ms:.1f}ms")
        if self.pearson_r < t["pearson_r"]["alert"]:
            issues.append(f"⚠️ Pearson r={self.pearson_r:.2f} below acceptable threshold")
        return issues


class HRVForecasterEvaluator:
    """
    Evaluates the HRV Forecaster against ground-truth Oura ring readings.

    Usage:
        evaluator = HRVForecasterEvaluator()
        kpis = evaluator.evaluate(predictions, actuals)
        print(kpis.alerts())
    """

    def evaluate(
        self,
        predictions: List[List[float]],   # shape: (n_users, 7) — 7-day forecasts
        actuals: List[List[float]],        # shape: (n_users, 7) — ground truth HRV ms
        baseline_mae_ms: float = 4.5,
    ) -> HRVForecasterKPIs:
        """
        Compute all HRV forecaster KPIs.

        Args:
            predictions: predicted HRV (ms) for next 7 days, per user
            actuals: observed HRV (ms) for next 7 days, per user
            baseline_mae_ms: previously recorded production MAE for drift comparison
        """
        pred_flat = np.array(predictions).flatten()
        act_flat = np.array(actuals).flatten()

        if len(pred_flat) == 0:
            return HRVForecasterKPIs()

        # ── Accuracy ───────────────────────────────────────────────
        errors = np.abs(pred_flat - act_flat)
        mae = float(np.mean(errors))
        rmse = float(np.sqrt(np.mean((pred_flat - act_flat) ** 2)))
        # MAPE: avoid division by zero
        nonzero_mask = act_flat != 0
        mape = float(np.mean(errors[nonzero_mask] / np.abs(act_flat[nonzero_mask])) * 100) if nonzero_mask.any() else 0.0

        # ── Directional Accuracy ───────────────────────────────────
        # For each user's 7-day series, check if daily direction matches
        directional_correct = []
        for pred_seq, act_seq in zip(predictions, actuals):
            pred_arr = np.array(pred_seq)
            act_arr = np.array(act_seq)
            if len(pred_arr) < 2:
                continue
            pred_dirs = np.sign(np.diff(pred_arr))
            act_dirs = np.sign(np.diff(act_arr))
            directional_correct.extend((pred_dirs == act_dirs).tolist())
        dir_acc = float(np.mean(directional_correct)) if directional_correct else 0.0

        # ── Within-5ms Band ────────────────────────────────────────
        within_band = float(np.mean(errors <= 5.0))

        # ── Pearson Correlation ────────────────────────────────────
        if len(pred_flat) > 2 and np.std(pred_flat) > 0 and np.std(act_flat) > 0:
            pearson_r = float(np.corrcoef(pred_flat, act_flat)[0, 1])
        else:
            pearson_r = 0.0

        # ── Rank Correlation (Spearman) ────────────────────────────
        # Compare user-level mean predicted HRV vs user-level mean actual HRV
        user_pred_means = [float(np.mean(p)) for p in predictions]
        user_act_means = [float(np.mean(a)) for a in actuals]
        rank_corr = 0.0
        if len(user_pred_means) >= 3:
            try:
                from scipy.stats import spearmanr
                rho, _ = spearmanr(user_pred_means, user_act_means)
                rank_corr = float(rho)
            except Exception:
                pass

        # ── Early Warning Lead Days ────────────────────────────────
        # How many days before the actual HRV drop does the model first predict one?
        lead_days = self._compute_early_warning_lead(predictions, actuals)

        # ── Drift Detection ────────────────────────────────────────
        drift_flag = mae > baseline_mae_ms * 1.20   # alert if >20% worse than baseline

        return HRVForecasterKPIs(
            mae_ms=round(mae, 2),
            rmse_ms=round(rmse, 2),
            mape_pct=round(mape, 2),
            directional_accuracy=round(dir_acc, 4),
            within_5ms_band_pct=round(within_band, 4),
            early_warning_lead_days=round(lead_days, 2),
            pearson_r=round(pearson_r, 4),
            rank_correlation=round(rank_corr, 4),
            baseline_mae_ms=baseline_mae_ms,
            drift_flag=drift_flag,
            n_samples=len(pred_flat),
        )

    def _compute_early_warning_lead(
        self,
        predictions: List[List[float]],
        actuals: List[List[float]],
        drop_threshold_pct: float = 0.10,
    ) -> float:
        """
        For each user, find the first day the model predicted a ≥10% HRV drop
        relative to the first day's HRV, then measure how many days before the
        actual drop occurred. Positive = model warned early (good).
        """
        leads = []
        for pred_seq, act_seq in zip(predictions, actuals):
            pred_arr = np.array(pred_seq)
            act_arr = np.array(act_seq)
            if len(pred_arr) < 2 or pred_arr[0] == 0:
                continue

            baseline = pred_arr[0]
            # First day model predicts ≥10% drop
            pred_drop_days = np.where(pred_arr / baseline < (1 - drop_threshold_pct))[0]
            if not len(pred_drop_days):
                continue

            act_baseline = act_arr[0] if act_arr[0] != 0 else 1.0
            act_drop_days = np.where(act_arr / act_baseline < (1 - drop_threshold_pct))[0]
            if not len(act_drop_days):
                continue

            lead = int(act_drop_days[0]) - int(pred_drop_days[0])
            leads.append(lead)

        return float(np.mean(leads)) if leads else 0.0

    def simulate_evaluation(self, n_users: int = 50, noise_ms: float = 4.0) -> HRVForecasterKPIs:
        """
        Generate synthetic evaluation data to demonstrate KPI computation.
        Production: replace with real Oura ring readings vs forecast.
        """
        np.random.seed(42)
        actuals = []
        predictions = []
        for _ in range(n_users):
            # Simulate a realistic 7-day HRV series (40-60ms range)
            base = np.random.uniform(40, 60)
            trend = np.random.choice([-0.5, 0.0, 0.5])
            act = [max(20, base + trend * d + np.random.normal(0, 2)) for d in range(7)]
            pred = [max(20, v + np.random.normal(0, noise_ms)) for v in act]
            actuals.append(act)
            predictions.append(pred)
        return self.evaluate(predictions, actuals)


# ─────────────────────────────────────────────
# EXPLORE RANKER KPIs
# ─────────────────────────────────────────────

@dataclass
class ExploreRankerKPIs:
    """
    KPIs for the Explore session recommendation ranker.

    Ranking quality (offline):
      ndcg_at_5         — NDCG@5: are the best sessions ranked highest? (target > 0.75)
      ndcg_at_10        — NDCG@10: broader ranking quality
      mrr               — Mean Reciprocal Rank: position of first genuinely helpful session
      precision_at_3    — Precision@3: how many of top-3 are relevant to the user's physio state

    Outcome metrics (online, from record_session_outcome feedback loop):
      hrv_delta_match_rate     — % of sessions where observed HRV direction matches predicted
      stress_delta_match_rate  — % where observed stress direction matches predicted
      outcome_spearman_rho     — Spearman ρ between predicted score and actual biometric improvement

    Engagement & coverage:
      session_completion_rate  — % of recommended sessions users complete
      catalog_coverage_pct     — % of catalog actually recommended (diversity signal)
      intent_alignment_rate    — % of recommendations matching the user's detected time-of-day intent
      repeat_recommendation_rate — % of slots taken by same top session repeatedly (staleness)

    Business:
      engagement_rate_7d       — Users who opened ≥1 Explore session in 7d / total active users
      behavior_change_rate_28d — Users who show improved HRV trend after 4 weeks of usage
    """
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    # Ranking quality
    ndcg_at_5: float = 0.0
    ndcg_at_10: float = 0.0
    mrr: float = 0.0
    precision_at_3: float = 0.0
    # Outcome metrics
    hrv_delta_match_rate: float = 0.0
    stress_delta_match_rate: float = 0.0
    outcome_spearman_rho: float = 0.0
    # Engagement & coverage
    session_completion_rate: float = 0.0
    catalog_coverage_pct: float = 0.0
    intent_alignment_rate: float = 0.0
    repeat_recommendation_rate: float = 0.0
    # Business
    engagement_rate_7d: float = 0.0
    behavior_change_rate_28d: float = 0.0
    n_sessions_evaluated: int = 0
    n_users: int = 0

    @property
    def thresholds(self) -> Dict[str, Any]:
        return {
            "ndcg_at_5":              {"target": 0.75, "alert": 0.60},
            "mrr":                    {"target": 0.70, "alert": 0.55},
            "precision_at_3":         {"target": 0.67, "alert": 0.50},
            "hrv_delta_match_rate":   {"target": 0.65, "alert": 0.50},
            "stress_delta_match_rate":{"target": 0.65, "alert": 0.50},
            "session_completion_rate":{"target": 0.60, "alert": 0.40},
            "intent_alignment_rate":  {"target": 0.80, "alert": 0.65},
            "engagement_rate_7d":     {"target": 0.50, "alert": 0.30},
        }

    def alerts(self) -> List[str]:
        issues = []
        t = self.thresholds
        checks = [
            ("ndcg_at_5",               self.ndcg_at_5,               "NDCG@5"),
            ("mrr",                     self.mrr,                     "MRR"),
            ("precision_at_3",          self.precision_at_3,          "Precision@3"),
            ("hrv_delta_match_rate",    self.hrv_delta_match_rate,    "HRV delta match rate"),
            ("stress_delta_match_rate", self.stress_delta_match_rate, "Stress delta match rate"),
            ("session_completion_rate", self.session_completion_rate, "Completion rate"),
            ("intent_alignment_rate",   self.intent_alignment_rate,   "Intent alignment"),
            ("engagement_rate_7d",      self.engagement_rate_7d,      "7d engagement"),
        ]
        for key, val, label in checks:
            if val < t[key]["alert"]:
                issues.append(f"⚠️ {label} {val:.0%} below alert threshold {t[key]['alert']:.0%}")
        if self.repeat_recommendation_rate > 0.40:
            issues.append(f"⚠️ High repeat recommendation rate {self.repeat_recommendation_rate:.0%} — diversity may be suffering")
        return issues


class ExploreRankerEvaluator:
    """
    Evaluates the Explore session ranker using offline relevance judgements
    and online outcome signals from the record_session_outcome feedback loop.
    """

    CATALOG_SIZE = 70   # total sessions in EXPLORE_CATALOG

    def compute_ranking_kpis(
        self,
        relevance_lists: List[List[float]],   # per-query: relevance of each ranked session (0-3)
        recommended_session_ids: List[List[str]],   # per-query: ranked session IDs
        all_session_ids: List[str],                  # full catalog IDs
        time_of_day_list: List[str],                 # per-query: "morning"/"evening"/etc.
        recommended_intents: List[List[str]],        # per-query: intents of ranked sessions
    ) -> Dict[str, float]:
        """
        Compute offline ranking KPIs from annotated relevance judgements.

        Relevance scale:
          3 = perfectly matches physio state + intent
          2 = good match
          1 = acceptable
          0 = irrelevant
        """
        ndcg5_scores, ndcg10_scores, mrr_scores, p3_scores = [], [], [], []
        intent_aligned = []

        time_intent_map = {
            "morning":   {"awaken", "focus"},
            "afternoon": {"focus", "reset"},
            "evening":   {"unwind_for_sleep", "relax"},
            "night":     {"unwind_for_sleep"},
        }

        for rel, rec_ids, tod, intents in zip(
            relevance_lists, recommended_session_ids,
            time_of_day_list, recommended_intents
        ):
            if not rel:
                continue
            ndcg5_scores.append(compute_ndcg(rel, k=5))
            ndcg10_scores.append(compute_ndcg(rel, k=10))

            # MRR: reciprocal rank of first highly-relevant session (relevance >= 2)
            rr = 0.0
            for rank, r in enumerate(rel, 1):
                if r >= 2:
                    rr = 1.0 / rank
                    break
            mrr_scores.append(rr)

            # Precision@3: fraction of top-3 with relevance >= 2
            top3 = rel[:3]
            p3_scores.append(sum(1 for r in top3 if r >= 2) / max(1, len(top3)))

            # Intent alignment: top-1 session intent should match time-of-day
            expected_intents = time_intent_map.get(tod, set())
            top_intents = set(intents[:1][0].split(",") if intents else [])
            intent_aligned.append(1.0 if top_intents & expected_intents else 0.0)

        # Catalog coverage
        all_recommended = {sid for ids in recommended_session_ids for sid in ids}
        coverage = len(all_recommended) / max(1, len(all_session_ids))

        # Repeat recommendation rate: sessions recommended in >40% of queries
        from collections import Counter
        flat_ids = [sid for ids in recommended_session_ids for sid in ids[:1]]  # top-1 per query
        counts = Counter(flat_ids)
        repeat_count = sum(1 for c in counts.values() if c / max(1, len(flat_ids)) > 0.40)
        repeat_rate = repeat_count / max(1, len(counts))

        return {
            "ndcg_at_5":               round(float(np.mean(ndcg5_scores)) if ndcg5_scores else 0, 4),
            "ndcg_at_10":              round(float(np.mean(ndcg10_scores)) if ndcg10_scores else 0, 4),
            "mrr":                     round(float(np.mean(mrr_scores)) if mrr_scores else 0, 4),
            "precision_at_3":          round(float(np.mean(p3_scores)) if p3_scores else 0, 4),
            "catalog_coverage_pct":    round(coverage, 4),
            "intent_alignment_rate":   round(float(np.mean(intent_aligned)) if intent_aligned else 0, 4),
            "repeat_recommendation_rate": round(repeat_rate, 4),
        }

    def compute_outcome_kpis(
        self,
        outcome_records: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        """
        Compute outcome KPIs from record_session_outcome() results.
        Each record has: predicted_hrv_delta, observed_hrv_delta,
                         predicted_stress_delta, observed_stress_delta,
                         recommendation_score, session_completed.
        """
        if not outcome_records:
            return {
                "hrv_delta_match_rate": 0.0,
                "stress_delta_match_rate": 0.0,
                "outcome_spearman_rho": 0.0,
                "session_completion_rate": 0.0,
            }

        hrv_matches, stress_matches = [], []
        pred_scores, actual_improvements = [], []
        completed = []

        for rec in outcome_records:
            completed.append(1 if rec.get("session_completed", False) else 0)
            if not rec.get("session_completed"):
                continue

            pred_hrv = rec.get("predicted_hrv_delta", 0.0)
            obs_hrv = rec.get("observed_hrv_delta", 0.0)
            pred_stress = rec.get("predicted_stress_delta", 0.0)
            obs_stress = rec.get("observed_stress_delta", 0.0)

            # Direction match: both positive or both negative
            if pred_hrv != 0 and obs_hrv != 0:
                hrv_matches.append(1 if np.sign(pred_hrv) == np.sign(obs_hrv) else 0)

            if pred_stress != 0 and obs_stress != 0:
                stress_matches.append(1 if np.sign(pred_stress) == np.sign(obs_stress) else 0)

            # For Spearman: recommendation_score vs actual_biometric_improvement
            score = rec.get("recommendation_score", 0.0)
            improvement = -obs_stress + obs_hrv * 10   # composite improvement signal
            pred_scores.append(score)
            actual_improvements.append(improvement)

        # Spearman ρ between ranker score and observed biometric improvement
        spearman_rho = 0.0
        if len(pred_scores) >= 3:
            try:
                from scipy.stats import spearmanr
                rho, _ = spearmanr(pred_scores, actual_improvements)
                spearman_rho = float(rho)
            except Exception:
                pass

        return {
            "hrv_delta_match_rate":   round(float(np.mean(hrv_matches)) if hrv_matches else 0, 4),
            "stress_delta_match_rate":round(float(np.mean(stress_matches)) if stress_matches else 0, 4),
            "outcome_spearman_rho":   round(spearman_rho, 4),
            "session_completion_rate":round(float(np.mean(completed)) if completed else 0, 4),
        }

    def compute_full_kpis(
        self,
        relevance_lists: List[List[float]],
        recommended_session_ids: List[List[str]],
        all_session_ids: List[str],
        time_of_day_list: List[str],
        recommended_intents: List[List[str]],
        outcome_records: List[Dict[str, Any]],
        engagement_rate_7d: float = 0.0,
        behavior_change_rate_28d: float = 0.0,
    ) -> ExploreRankerKPIs:
        ranking = self.compute_ranking_kpis(
            relevance_lists, recommended_session_ids,
            all_session_ids, time_of_day_list, recommended_intents,
        )
        outcomes = self.compute_outcome_kpis(outcome_records)

        return ExploreRankerKPIs(
            ndcg_at_5=ranking["ndcg_at_5"],
            ndcg_at_10=ranking["ndcg_at_10"],
            mrr=ranking["mrr"],
            precision_at_3=ranking["precision_at_3"],
            catalog_coverage_pct=ranking["catalog_coverage_pct"],
            intent_alignment_rate=ranking["intent_alignment_rate"],
            repeat_recommendation_rate=ranking["repeat_recommendation_rate"],
            hrv_delta_match_rate=outcomes["hrv_delta_match_rate"],
            stress_delta_match_rate=outcomes["stress_delta_match_rate"],
            outcome_spearman_rho=outcomes["outcome_spearman_rho"],
            session_completion_rate=outcomes["session_completion_rate"],
            engagement_rate_7d=engagement_rate_7d,
            behavior_change_rate_28d=behavior_change_rate_28d,
            n_sessions_evaluated=sum(len(r) for r in relevance_lists),
            n_users=len(relevance_lists),
        )

    def simulate_evaluation(self, n_users: int = 40) -> ExploreRankerKPIs:
        """
        Simulate KPI computation with synthetic data.
        Production: plug in real annotated judgements + outcome_records.
        """
        np.random.seed(42)
        from models.explore.explore_catalog import EXPLORE_CATALOG
        all_ids = [s.session_id for s in EXPLORE_CATALOG]
        time_options = ["morning", "afternoon", "evening", "night"]
        intent_options = ["awaken", "focus", "reset", "relax", "unwind_for_sleep"]

        relevance_lists, rec_ids, tod_list, rec_intents = [], [], [], []
        for _ in range(n_users):
            # Top-5 recommendations with realistic relevance scores
            rel = sorted(np.random.choice([0, 1, 2, 3], size=5, p=[0.1, 0.2, 0.4, 0.3]),
                         reverse=True)
            ids = list(np.random.choice(all_ids, size=5, replace=False))
            tod = np.random.choice(time_options)
            intents = [np.random.choice(intent_options) for _ in range(5)]
            relevance_lists.append(list(rel))
            rec_ids.append(ids)
            tod_list.append(tod)
            rec_intents.append(intents)

        # Simulate outcome records
        outcome_records = []
        for _ in range(n_users):
            outcome_records.append({
                "session_completed": np.random.random() > 0.35,
                "predicted_hrv_delta":   np.random.uniform(0.03, 0.12),
                "observed_hrv_delta":    np.random.uniform(-0.02, 0.15),
                "predicted_stress_delta": np.random.uniform(-8, -2),
                "observed_stress_delta":  np.random.uniform(-10, 2),
                "recommendation_score":   np.random.uniform(0.5, 1.0),
            })

        return self.compute_full_kpis(
            relevance_lists, rec_ids, all_ids,
            tod_list, rec_intents, outcome_records,
            engagement_rate_7d=0.54,
            behavior_change_rate_28d=0.38,
        )


# ─────────────────────────────────────────────
# COMBINED KPI DASHBOARD
# ─────────────────────────────────────────────

@dataclass
class KPIDashboard:
    """Aggregated KPI snapshot across all models"""
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    hrv_forecaster: Optional[HRVForecasterKPIs] = None
    explore_ranker: Optional[ExploreRankerKPIs] = None
    system: Optional[SystemMetrics] = None

    def summary(self) -> Dict[str, Any]:
        """Return a flat summary dict suitable for API response or logging"""
        out: Dict[str, Any] = {"timestamp": self.timestamp, "alerts": []}

        if self.hrv_forecaster:
            h = self.hrv_forecaster
            out["hrv_forecaster"] = {
                "mae_ms":               h.mae_ms,
                "rmse_ms":              h.rmse_ms,
                "mape_pct":             h.mape_pct,
                "directional_accuracy": f"{h.directional_accuracy:.0%}",
                "within_5ms_band_pct":  f"{h.within_5ms_band_pct:.0%}",
                "early_warning_lead_days": h.early_warning_lead_days,
                "pearson_r":            h.pearson_r,
                "drift_flag":           h.drift_flag,
                "n_samples":            h.n_samples,
                "status":               "🔴 ALERT" if h.alerts() else "🟢 OK",
            }
            out["alerts"].extend(h.alerts())

        if self.explore_ranker:
            e = self.explore_ranker
            out["explore_ranker"] = {
                "ndcg_at_5":                f"{e.ndcg_at_5:.3f}",
                "ndcg_at_10":               f"{e.ndcg_at_10:.3f}",
                "mrr":                      f"{e.mrr:.3f}",
                "precision_at_3":           f"{e.precision_at_3:.0%}",
                "hrv_delta_match_rate":     f"{e.hrv_delta_match_rate:.0%}",
                "stress_delta_match_rate":  f"{e.stress_delta_match_rate:.0%}",
                "outcome_spearman_rho":     e.outcome_spearman_rho,
                "session_completion_rate":  f"{e.session_completion_rate:.0%}",
                "catalog_coverage_pct":     f"{e.catalog_coverage_pct:.0%}",
                "intent_alignment_rate":    f"{e.intent_alignment_rate:.0%}",
                "engagement_rate_7d":       f"{e.engagement_rate_7d:.0%}",
                "behavior_change_rate_28d": f"{e.behavior_change_rate_28d:.0%}",
                "n_users":                  e.n_users,
                "status":                   "🔴 ALERT" if e.alerts() else "🟢 OK",
            }
            out["alerts"].extend(e.alerts())

        out["overall_status"] = "🔴 ACTION REQUIRED" if out["alerts"] else "🟢 ALL SYSTEMS HEALTHY"
        return out


def run_kpi_dashboard() -> KPIDashboard:
    """
    Run simulated KPI evaluation across all models.
    Production: replace simulate_evaluation() calls with real data loaders.
    """
    hrv_eval = HRVForecasterEvaluator()
    explore_eval = ExploreRankerEvaluator()

    hrv_kpis = hrv_eval.simulate_evaluation(n_users=50)
    explore_kpis = explore_eval.simulate_evaluation(n_users=40)

    return KPIDashboard(
        hrv_forecaster=hrv_kpis,
        explore_ranker=explore_kpis,
        system=SystemMetrics(
            retrieval_recall_at_10=0.78,
            retrieval_ndcg=explore_kpis.ndcg_at_10,
            ranking_calibration=explore_kpis.outcome_spearman_rho,
            llm_pass_rate=0.87,
            avg_latency_ms=210,
            p95_latency_ms=480,
            insight_engagement_rate=explore_kpis.engagement_rate_7d,
            behavior_change_rate_7d=explore_kpis.behavior_change_rate_28d,
        ),
    )
