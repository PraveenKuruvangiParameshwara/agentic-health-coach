"""
MyOura - A/B Testing & Experiment Framework
Design and analyze health behavior experiments.
Implements the causal inference methodology from the personalization engine.
"""
import uuid
import hashlib
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from datetime import datetime
from scipy import stats
from loguru import logger


@dataclass
class Experiment:
    """A health behavior change experiment"""
    experiment_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    hypothesis: str = ""
    treatment_description: str = ""
    control_description: str = ""
    primary_metric: str = "sleep_score"
    secondary_metrics: List[str] = field(default_factory=list)
    target_sample_size: int = 400
    duration_days: int = 30
    status: str = "draft"   # draft / running / completed
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class ExperimentManager:
    """
    Manages A/B experiments for health personalization.
    Handles user assignment, outcome tracking, and statistical analysis.
    """

    def assign_user(self, user_id: str, experiment_id: str, treatment_ratio: float = 0.5) -> str:
        """
        Deterministic assignment: same user always gets same arm.
        Uses hash of user_id + experiment_id for reproducibility.
        """
        hash_input = f"{user_id}:{experiment_id}"
        hash_val = int(hashlib.md5(hash_input.encode()).hexdigest(), 16)
        bucket = (hash_val % 1000) / 1000
        return "treatment" if bucket < treatment_ratio else "control"

    def analyze(
        self,
        control_outcomes: List[float],
        treatment_outcomes: List[float],
        experiment_name: str = "experiment",
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """Full statistical analysis of experiment results"""
        ctrl = np.array(control_outcomes)
        trt = np.array(treatment_outcomes)

        # Effect size
        pooled_std = np.sqrt((ctrl.var() + trt.var()) / 2)
        cohens_d = (trt.mean() - ctrl.mean()) / max(pooled_std, 1e-8)

        # T-test
        t_stat, p_value = stats.ttest_ind(trt, ctrl)

        # 95% CI for difference
        diff = trt.mean() - ctrl.mean()
        se = np.sqrt(ctrl.var() / len(ctrl) + trt.var() / len(trt))
        ci_low = diff - 1.96 * se
        ci_high = diff + 1.96 * se

        # Power
        power = 1 - stats.norm.cdf(
            stats.norm.ppf(1 - alpha) - abs(cohens_d) * np.sqrt(len(ctrl) / 2)
        )

        significant = bool(p_value < alpha)
        winner = "treatment" if (significant and diff > 0) else "control" if (significant and diff < 0) else "no_winner"

        return {
            "experiment": experiment_name,
            "n_control": len(ctrl),
            "n_treatment": len(trt),
            "control_mean": round(float(ctrl.mean()), 3),
            "treatment_mean": round(float(trt.mean()), 3),
            "absolute_lift": round(float(diff), 3),
            "relative_lift_pct": round(float(diff / max(abs(ctrl.mean()), 1e-8) * 100), 2),
            "cohens_d": round(float(cohens_d), 3),
            "effect_size_label": "large" if abs(cohens_d) >= 0.8 else "medium" if abs(cohens_d) >= 0.5 else "small",
            "p_value": round(float(p_value), 5),
            "significant": significant,
            "ci_95": [round(float(ci_low), 3), round(float(ci_high), 3)],
            "statistical_power": round(float(power), 3),
            "winner": winner,
            "recommendation": self._recommendation(significant, diff, cohens_d, p_value),
        }

    def _recommendation(self, sig: bool, diff: float, d: float, p: float) -> str:
        if sig and diff > 0 and abs(d) >= 0.3:
            return f"✅ Ship: statistically significant positive effect (d={d:.2f})"
        elif sig and diff < 0:
            return f"❌ Don't ship: negative effect detected"
        elif not sig and p > 0.2:
            return "🔄 Extend study: insufficient signal — increase sample size or duration"
        else:
            return f"⚠️ Borderline: replicate with larger sample before deciding"

    def required_sample_size(
        self, effect_size: float = 0.3, alpha: float = 0.05, power: float = 0.80
    ) -> int:
        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = stats.norm.ppf(power)
        n = ((z_alpha + z_beta) / max(effect_size, 1e-8)) ** 2 * 2
        return int(np.ceil(n))


experiment_manager = ExperimentManager()
