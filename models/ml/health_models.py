"""
MyOura - Machine Learning Models
Classical ML for health scoring, anomaly detection, and prediction.
Implements the recommendation engine layer that feeds the LLM serving layer.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score, mean_squared_error
from sklearn.neighbors import NearestNeighbors
from scipy.stats import pearsonr
import joblib
from loguru import logger


# ─────────────────────────────────────────────
# SLEEP QUALITY PREDICTOR
# ─────────────────────────────────────────────

class SleepQualityPredictor:
    """
    Predicts tomorrow's sleep quality score based on today's activity + biometrics.
    Classical ML: GradientBoostingRegressor trained on longitudinal health data.
    """

    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.8, random_state=42
        )
        self.scaler = StandardScaler()
        self.feature_names = [
            "hrv_rmssd", "resting_hr", "active_calories", "steps",
            "stress_score", "temperature_delta", "previous_sleep_score",
            "sleep_debt_7d", "workout_intensity", "mindful_minutes",
            "bedtime_hour", "caffeine_after_2pm", "alcohol_units",
        ]
        self.is_trained = False

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Feature engineering for sleep prediction"""
        df = df.copy()

        # Circadian timing features
        df["bedtime_deviation"] = abs(df["bedtime_hour"] - 23.0)  # deviation from optimal
        df["hrv_pct_from_baseline"] = (df["hrv_rmssd"] - df["hrv_rmssd"].rolling(30).mean()) / \
                                       df["hrv_rmssd"].rolling(30).mean().clip(1)

        # Recovery load features
        df["activity_load_ratio"] = df["active_calories"] / df["active_calories"].rolling(7).mean().clip(1)
        df["sleep_debt_normalized"] = df["sleep_debt_7d"] / 14  # normalize to 0-1

        return df

    def train(self, historical_df: pd.DataFrame, target_col: str = "next_day_sleep_score"):
        """Train on historical health data"""
        df = self._engineer_features(historical_df)
        available_features = [f for f in self.feature_names if f in df.columns]

        X = df[available_features].fillna(df[available_features].mean())
        y = df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)
        train_rmse = np.sqrt(mean_squared_error(y_train, self.model.predict(X_train_scaled)))
        test_rmse = np.sqrt(mean_squared_error(y_test, self.model.predict(X_test_scaled)))

        logger.info(f"SleepQualityPredictor — Train RMSE: {train_rmse:.2f}, Test RMSE: {test_rmse:.2f}")
        self.is_trained = True
        return {"train_rmse": train_rmse, "test_rmse": test_rmse}

    def predict(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Predict tomorrow's sleep score and explain key drivers"""
        if not self.is_trained:
            return {"predicted_score": 75, "confidence": 0.0, "drivers": []}

        available_features = [f for f in self.feature_names if f in features]
        X = np.array([[features.get(f, 0) for f in available_features]])
        X_scaled = self.scaler.transform(X)
        score = float(self.model.predict(X_scaled)[0])

        # Feature importance for explanation
        importances = dict(zip(available_features, self.model.feature_importances_))
        top_drivers = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:3]

        return {
            "predicted_score": round(max(0, min(100, score)), 1),
            "confidence": 0.78,
            "top_drivers": [{"feature": f, "importance": round(imp, 3)} for f, imp in top_drivers],
        }

    def save(self, path: str):
        joblib.dump({"model": self.model, "scaler": self.scaler}, path)

    def load(self, path: str):
        data = joblib.load(path)
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.is_trained = True


# ─────────────────────────────────────────────
# ANOMALY DETECTOR (illness early detection)
# ─────────────────────────────────────────────

class HealthAnomalyDetector:
    """
    Detects physiological anomalies using Isolation Forest.
    Flags potential illness, overtraining, or metabolic changes before the user notices.
    """

    def __init__(self, contamination: float = 0.05):
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=100,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.feature_names = [
            "hrv_rmssd", "resting_hr", "temperature_delta",
            "respiratory_rate", "sleep_efficiency", "hrv_pct_change"
        ]
        self.is_trained = False

    def train(self, normal_data_df: pd.DataFrame):
        """Train on baseline (normal) health data"""
        X = normal_data_df[self.feature_names].fillna(normal_data_df[self.feature_names].mean())
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_trained = True
        logger.info("HealthAnomalyDetector trained on baseline data")

    def detect(self, current_metrics: Dict[str, float]) -> Dict[str, Any]:
        """Detect anomalies in current readings vs. baseline"""
        if not self.is_trained:
            return {"is_anomaly": False, "anomaly_score": 0.0, "signals": []}

        X = np.array([[current_metrics.get(f, 0) for f in self.feature_names]])
        X_scaled = self.scaler.transform(X)
        prediction = self.model.predict(X_scaled)[0]  # -1 = anomaly, 1 = normal
        score = float(self.model.score_samples(X_scaled)[0])

        anomaly_signals = []
        if current_metrics.get("temperature_delta", 0) > 0.5:
            anomaly_signals.append("Elevated body temperature (+0.5°C above baseline)")
        if current_metrics.get("hrv_pct_change", 0) < -0.25:
            anomaly_signals.append("HRV dropped >25% from baseline")
        if current_metrics.get("resting_hr", 60) > 75:
            anomaly_signals.append("Elevated resting heart rate")

        return {
            "is_anomaly": bool(prediction == -1),
            "anomaly_score": round(score, 4),
            "signals": anomaly_signals,
            "recommendation": "Consider rest day and monitor symptoms" if prediction == -1 else "Metrics within normal range",
        }


# ─────────────────────────────────────────────
# INTERVENTION RECOMMENDER (collaborative filtering)
# ─────────────────────────────────────────────

class InterventionRecommender:
    """
    Collaborative filtering-based intervention recommender.
    Finds users with similar health patterns and surfaces interventions
    that worked for the most similar cohort.

    Implements the collaborative filtering layer of the personalization engine.
    """

    def __init__(self, n_neighbors: int = 10):
        self.knn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
        self.user_embeddings: Optional[np.ndarray] = None
        self.user_ids: List[str] = []
        self.intervention_outcomes: Dict[str, Dict] = {}  # user_id → {intervention: outcome_score}
        self.is_trained = False

    def fit(self, user_embeddings: Dict[str, List[float]], outcomes: Dict[str, Dict]):
        """
        Train on user state embeddings and intervention outcomes.
        user_embeddings: {user_id: [20-dim state vector]}
        outcomes: {user_id: {intervention_name: success_rate}}
        """
        self.user_ids = list(user_embeddings.keys())
        self.user_embeddings = np.array([user_embeddings[uid] for uid in self.user_ids])
        self.intervention_outcomes = outcomes
        self.knn.fit(self.user_embeddings)
        self.is_trained = True
        logger.info(f"InterventionRecommender fitted on {len(self.user_ids)} users")

    def recommend(
        self,
        target_embedding: List[float],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Find similar users and aggregate their successful interventions.
        Returns ranked list of interventions with predicted success probability.
        """
        if not self.is_trained:
            return self._default_recommendations()

        query = np.array(target_embedding).reshape(1, -1)
        distances, indices = self.knn.kneighbors(query)

        # Aggregate intervention outcomes from similar users
        intervention_scores: Dict[str, List[float]] = {}
        for dist, idx in zip(distances[0], indices[0]):
            similarity = 1 - dist
            uid = self.user_ids[idx]
            user_outcomes = self.intervention_outcomes.get(uid, {})
            for intervention, score in user_outcomes.items():
                if intervention not in intervention_scores:
                    intervention_scores[intervention] = []
                intervention_scores[intervention].append(score * similarity)

        # Weighted average
        recommendations = []
        for intervention, scores in intervention_scores.items():
            avg_score = np.mean(scores)
            recommendations.append({
                "intervention": intervention,
                "predicted_success_rate": round(float(avg_score), 3),
                "based_on_n_users": len(scores),
            })

        return sorted(recommendations, key=lambda x: x["predicted_success_rate"], reverse=True)[:top_k]

    def _default_recommendations(self) -> List[Dict]:
        return [
            {"intervention": "consistent_bedtime", "predicted_success_rate": 0.78, "based_on_n_users": 0},
            {"intervention": "morning_walk_10min", "predicted_success_rate": 0.72, "based_on_n_users": 0},
            {"intervention": "box_breathing_evening", "predicted_success_rate": 0.65, "based_on_n_users": 0},
        ]


# ─────────────────────────────────────────────
# READINESS SCORING MODEL
# ─────────────────────────────────────────────

class ReadinessScoringModel:
    """
    Multi-dimensional readiness scoring — analogous to Ditto's 6-dimension ranking.
    Combines HRV, sleep, activity load, temperature, and HR into a composite readiness score.
    Each dimension scored independently, then weighted aggregate computed.
    """

    DIMENSION_WEIGHTS = {
        "hrv_score": 0.30,
        "sleep_score": 0.25,
        "activity_balance_score": 0.20,
        "temperature_score": 0.10,
        "heart_rate_score": 0.15,
    }

    def score(self, metrics: Dict[str, float]) -> Dict[str, Any]:
        """Compute multi-dimensional readiness score with breakdown"""

        # HRV dimension
        hrv_pct = metrics.get("hrv_pct_change_from_baseline", 0)
        hrv_score = 75 + hrv_pct * 100  # +1% change = +1 point

        # Sleep dimension
        sleep_score = metrics.get("last_night_sleep_score", 75)

        # Activity balance (penalize overtraining)
        activity_load_ratio = metrics.get("activity_load_ratio", 1.0)
        activity_balance_score = 100 - max(0, (activity_load_ratio - 1.2) * 50)

        # Temperature dimension (lower is better for readiness)
        temp_delta = metrics.get("temperature_delta", 0)
        temperature_score = max(0, 100 - abs(temp_delta) * 50)

        # Heart rate dimension
        hr_delta = metrics.get("resting_hr_pct_change", 0)
        heart_rate_score = 100 - abs(hr_delta) * 100

        dimensions = {
            "hrv_score": max(0, min(100, hrv_score)),
            "sleep_score": sleep_score,
            "activity_balance_score": max(0, min(100, activity_balance_score)),
            "temperature_score": temperature_score,
            "heart_rate_score": max(0, min(100, heart_rate_score)),
        }

        # Weighted composite
        composite = sum(
            dimensions[dim] * weight
            for dim, weight in self.DIMENSION_WEIGHTS.items()
            if dim in dimensions
        )

        severity = "thriving" if composite >= 85 else "good" if composite >= 70 else "needs_attention" if composite >= 50 else "concerning"

        return {
            "readiness_score": round(composite, 1),
            "severity": severity,
            "dimensions": {k: round(v, 1) for k, v in dimensions.items()},
            "recommendations": self._generate_recommendations(dimensions, metrics),
        }

    def _generate_recommendations(self, dimensions: Dict, metrics: Dict) -> List[str]:
        recs = []
        if dimensions["hrv_score"] < 65:
            recs.append("HRV is below baseline — choose light activity or rest today")
        if dimensions["sleep_score"] < 70:
            recs.append("Sleep quality was lower than usual — prioritize an earlier bedtime tonight")
        if dimensions["activity_balance_score"] < 60:
            recs.append("High training load accumulated — schedule active recovery")
        if dimensions["temperature_score"] < 70:
            recs.append("Elevated skin temperature detected — monitor for illness onset")
        return recs


# Instantiate models
sleep_predictor = SleepQualityPredictor()
anomaly_detector = HealthAnomalyDetector()
intervention_recommender = InterventionRecommender()
readiness_scorer = ReadinessScoringModel()
