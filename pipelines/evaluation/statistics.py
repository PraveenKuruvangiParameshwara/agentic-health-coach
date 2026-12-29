"""
MyOura - Statistics & Causal Inference
Mathematical tools for health data analysis, experiment design, and causal reasoning.
"""
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from loguru import logger


# ─────────────────────────────────────────────
# ROLLING STATISTICS FOR HEALTH METRICS
# ─────────────────────────────────────────────

def compute_rolling_stats(series: pd.Series, window: int = 7) -> pd.DataFrame:
    """Compute rolling mean, std, EMA for a health metric"""
    return pd.DataFrame({
        "raw": series,
        f"rolling_mean_{window}d": series.rolling(window).mean(),
        f"rolling_std_{window}d": series.rolling(window).std(),
        f"ema_{window}d": series.ewm(span=window).mean(),
        "z_score": (series - series.rolling(30).mean()) / (series.rolling(30).std() + 1e-8),
        "pct_from_30d_baseline": (series - series.rolling(30).mean()) / (series.rolling(30).mean() + 1e-8) * 100,
    })


def compute_sleep_debt(sleep_hours_series: pd.Series, target_hours: float = 7.5) -> pd.Series:
    """
    Compute cumulative sleep debt with exponential decay.
    Debt builds when you sleep less than target, recovers when you sleep more.
    """
    daily_deficit = target_hours - sleep_hours_series
    # Exponential decay: debt reduces by 50% when you have a surplus night
    debt = []
    accumulated = 0
    for deficit in daily_deficit:
        accumulated = max(0, accumulated + deficit)
        accumulated *= 0.70  # 30% decay per day
        debt.append(accumulated)
    return pd.Series(debt, index=sleep_hours_series.index)


def detect_anomaly_zscore(series: pd.Series, threshold: float = 2.5) -> pd.Series:
    """Flag anomalous readings using z-score"""
    rolling_mean = series.rolling(30, min_periods=7).mean()
    rolling_std = series.rolling(30, min_periods=7).std()
    z_scores = (series - rolling_mean) / (rolling_std + 1e-8)
    return abs(z_scores) > threshold


# ─────────────────────────────────────────────
# CORRELATION ANALYSIS
# ─────────────────────────────────────────────

def compute_health_correlations(df: pd.DataFrame, lag_days: int = 1) -> Dict[str, float]:
    """
    Compute lagged correlations between health metrics.
    E.g., does yesterday's activity predict today's sleep quality?
    """
    health_cols = ["sleep_score", "hrv_rmssd", "readiness_score", "steps", "stress_score", "active_calories"]
    available = [c for c in health_cols if c in df.columns]

    correlations = {}
    target = "sleep_score"

    if target not in available:
        return {}

    for col in available:
        if col == target:
            continue
        # Lagged correlation: col[t-lag] vs target[t]
        lagged = df[col].shift(lag_days)
        mask = lagged.notna() & df[target].notna()
        if mask.sum() < 10:
            continue
        r, p = stats.pearsonr(lagged[mask], df[target][mask])
        correlations[f"{col}_lag{lag_days}d_vs_sleep"] = {
            "correlation": round(r, 3),
            "p_value": round(p, 4),
            "significant": p < 0.05,
            "interpretation": _interpret_correlation(r, col),
        }

    return correlations


def _interpret_correlation(r: float, predictor: str) -> str:
    direction = "higher" if r > 0 else "lower"
    strength = "strongly" if abs(r) > 0.5 else "moderately" if abs(r) > 0.3 else "weakly"
    return f"{predictor} {strength} correlates with {direction} sleep quality the following day"


# ─────────────────────────────────────────────
# CAUSAL INFERENCE
# ─────────────────────────────────────────────

@dataclass
class ExperimentResult:
    """Result of a health behavior experiment"""
    treatment_name: str
    control_mean: float
    treatment_mean: float
    effect_size: float           # Cohen's d
    p_value: float
    confidence_interval: Tuple[float, float]
    is_significant: bool
    power: float
    recommendation: str


def analyze_health_experiment(
    control_outcomes: List[float],
    treatment_outcomes: List[float],
    treatment_name: str = "intervention",
    alpha: float = 0.05,
) -> ExperimentResult:
    """
    Analyze a randomized health experiment.
    E.g., "consistent bedtime" group vs control group sleep scores.
    """
    control_arr = np.array(control_outcomes)
    treatment_arr = np.array(treatment_outcomes)

    # Two-sample t-test
    t_stat, p_value = stats.ttest_ind(treatment_arr, control_arr)

    # Effect size (Cohen's d)
    pooled_std = np.sqrt((control_arr.var() + treatment_arr.var()) / 2)
    cohens_d = (treatment_arr.mean() - control_arr.mean()) / (pooled_std + 1e-8)

    # 95% Confidence interval for mean difference
    diff = treatment_arr.mean() - control_arr.mean()
    se = np.sqrt(control_arr.var() / len(control_arr) + treatment_arr.var() / len(treatment_arr))
    ci = (round(diff - 1.96 * se, 2), round(diff + 1.96 * se, 2))

    # Statistical power estimate
    power = 1 - stats.norm.cdf(stats.norm.ppf(1 - alpha) - abs(cohens_d) * np.sqrt(len(control_arr) / 2))

    # Interpretation
    if p_value < alpha and cohens_d > 0:
        rec = f"{treatment_name} shows a statistically significant positive effect (d={cohens_d:.2f}). Recommend adoption."
    elif p_value < alpha and cohens_d < 0:
        rec = f"{treatment_name} shows a significant NEGATIVE effect. Do not adopt."
    else:
        rec = f"No significant effect detected (p={p_value:.3f}). Extend study duration or increase sample size."

    return ExperimentResult(
        treatment_name=treatment_name,
        control_mean=round(float(control_arr.mean()), 2),
        treatment_mean=round(float(treatment_arr.mean()), 2),
        effect_size=round(float(cohens_d), 3),
        p_value=round(float(p_value), 4),
        confidence_interval=ci,
        is_significant=bool(p_value < alpha),
        power=round(float(power), 3),
        recommendation=rec,
    )


def compute_sample_size(
    effect_size: float = 0.3,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Calculate required sample size for a health experiment"""
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    n = ((z_alpha + z_beta) / effect_size) ** 2 * 2
    return int(np.ceil(n))


def propensity_score_matching(
    data: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    covariate_cols: List[str],
) -> Dict[str, Any]:
    """
    Propensity Score Matching for observational causal inference.
    Controls for confounders when random assignment isn't possible.

    Example: "Did users who received the sleep insight actually sleep better,
    or were they already better sleepers who engaged more?"
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import NearestNeighbors

    X = data[covariate_cols].fillna(data[covariate_cols].mean())
    T = data[treatment_col]
    Y = data[outcome_col]

    # Estimate propensity scores
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X, T)
    propensity_scores = lr.predict_proba(X)[:, 1]

    # Match treated to control by propensity score
    treated_idx = np.where(T == 1)[0]
    control_idx = np.where(T == 0)[0]

    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(propensity_scores[control_idx].reshape(-1, 1))
    distances, matched_idx = nn.kneighbors(propensity_scores[treated_idx].reshape(-1, 1))
    matched_control_idx = control_idx[matched_idx.flatten()]

    # Compute ATE (Average Treatment Effect) on matched sample
    treated_outcomes = Y.iloc[treated_idx].values
    control_outcomes = Y.iloc[matched_control_idx].values

    ate = treated_outcomes.mean() - control_outcomes.mean()
    t_stat, p_value = stats.ttest_ind(treated_outcomes, control_outcomes)

    return {
        "ate": round(float(ate), 3),
        "treated_mean": round(float(treated_outcomes.mean()), 2),
        "control_mean": round(float(control_outcomes.mean()), 2),
        "p_value": round(float(p_value), 4),
        "is_significant": bool(p_value < 0.05),
        "n_matched_pairs": len(treated_idx),
        "interpretation": (
            f"After controlling for confounders, the intervention is associated with "
            f"a {ate:+.2f} point change in {outcome_col} (p={p_value:.3f})"
        ),
    }


# ─────────────────────────────────────────────
# UPLIFT MODELING
# ─────────────────────────────────────────────

def compute_uplift_by_segment(
    data: pd.DataFrame,
    segment_col: str,
    treatment_col: str,
    outcome_col: str,
) -> pd.DataFrame:
    """
    Compute treatment uplift for each user segment.
    Identifies which users benefit most from personalized interventions.

    Based on Oura JD: "Identify which user segments respond most to personalized insights"
    """
    results = []
    for segment in data[segment_col].unique():
        seg_data = data[data[segment_col] == segment]
        treated = seg_data[seg_data[treatment_col] == 1][outcome_col]
        control = seg_data[seg_data[treatment_col] == 0][outcome_col]

        if len(treated) < 5 or len(control) < 5:
            continue

        uplift = treated.mean() - control.mean()
        _, p = stats.ttest_ind(treated, control)

        results.append({
            "segment": segment,
            "uplift": round(float(uplift), 3),
            "treated_mean": round(float(treated.mean()), 2),
            "control_mean": round(float(control.mean()), 2),
            "p_value": round(float(p), 4),
            "n_treated": len(treated),
            "n_control": len(control),
            "is_significant": p < 0.05,
        })

    return pd.DataFrame(results).sort_values("uplift", ascending=False)
