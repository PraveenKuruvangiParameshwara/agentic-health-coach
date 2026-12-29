"""
MyOura - Databricks MCP Connector
Connects to Databricks via MCP protocol for all data operations
"""
import os
from typing import Any, Dict, List, Optional
from loguru import logger
from databricks import sql
from databricks.sdk import WorkspaceClient
import pandas as pd
from config.settings import settings


class DatabricksMCPConnector:
    """
    MCP (Model Context Protocol) connector for Databricks.
    Provides data access for all health metrics.
    """

    def __init__(self):
        self.host = settings.databricks_host
        self.token = settings.databricks_token
        self.http_path = settings.databricks_http_path
        self.catalog = settings.databricks_catalog
        self.schema = settings.databricks_schema
        self._connection = None

    def _get_connection(self):
        if not self._connection:
            self._connection = sql.connect(
                server_hostname=self.host.replace("https://", ""),
                http_path=self.http_path,
                access_token=self.token,
            )
        return self._connection

    def execute_query(self, query: str, params: Optional[List] = None) -> pd.DataFrame:
        """Execute SQL and return DataFrame"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(query, params or [])
            result = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]
            return pd.DataFrame(result, columns=columns)
        except Exception as e:
            logger.error(f"Databricks query failed: {e}")
            raise

    def get_user_sleep_history(self, user_id: str, days: int = 30) -> pd.DataFrame:
        query = f"""
        SELECT * FROM {self.catalog}.{self.schema}.sleep_records
        WHERE user_id = ?
        AND date >= CURRENT_DATE - INTERVAL {days} DAYS
        ORDER BY date DESC
        """
        return self.execute_query(query, [user_id])

    def get_user_hrv_history(self, user_id: str, days: int = 30) -> pd.DataFrame:
        query = f"""
        SELECT * FROM {self.catalog}.{self.schema}.hrv_records
        WHERE user_id = ?
        AND date >= CURRENT_DATE - INTERVAL {days} DAYS
        ORDER BY date DESC
        """
        return self.execute_query(query, [user_id])

    def get_user_activity_history(self, user_id: str, days: int = 30) -> pd.DataFrame:
        query = f"""
        SELECT * FROM {self.catalog}.{self.schema}.activity_records
        WHERE user_id = ?
        AND date >= CURRENT_DATE - INTERVAL {days} DAYS
        ORDER BY date DESC
        """
        return self.execute_query(query, [user_id])

    def get_user_readiness_history(self, user_id: str, days: int = 30) -> pd.DataFrame:
        query = f"""
        SELECT * FROM {self.catalog}.{self.schema}.readiness_records
        WHERE user_id = ?
        AND date >= CURRENT_DATE - INTERVAL {days} DAYS
        ORDER BY date DESC
        """
        return self.execute_query(query, [user_id])

    def get_user_state(self, user_id: str) -> Dict[str, Any]:
        """Build rich longitudinal user state for personalization engine"""
        query = f"""
        SELECT
            u.user_id,
            u.date_of_birth,
            u.sex,
            u.height_cm,
            u.weight_kg,
            u.primary_goal,
            -- Sleep metrics (7-day rolling)
            AVG(s.sleep_score) OVER (
                PARTITION BY u.user_id ORDER BY s.date
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) AS avg_sleep_score_7d,
            -- HRV metrics (30-day baseline)
            AVG(h.hrv_rmssd) OVER (
                PARTITION BY u.user_id ORDER BY h.date
                ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
            ) AS hrv_baseline_30d,
            -- Activity metrics (7-day rolling)
            AVG(a.steps) OVER (
                PARTITION BY u.user_id ORDER BY a.date
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) AS avg_steps_7d,
            AVG(a.active_calories) OVER (
                PARTITION BY u.user_id ORDER BY a.date
                ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
            ) AS avg_active_calories_7d
        FROM {self.catalog}.{self.schema}.user_profiles u
        LEFT JOIN {self.catalog}.{self.schema}.sleep_records s
            ON u.user_id = s.user_id
        LEFT JOIN {self.catalog}.{self.schema}.hrv_records h
            ON u.user_id = h.user_id AND s.date = h.date
        LEFT JOIN {self.catalog}.{self.schema}.activity_records a
            ON u.user_id = a.user_id AND s.date = a.date
        WHERE u.user_id = ?
        ORDER BY s.date DESC
        LIMIT 1
        """
        df = self.execute_query(query, [user_id])
        return df.to_dict(orient="records")[0] if not df.empty else {}

    def save_insight(self, insight: Dict[str, Any]) -> bool:
        """Save AI-generated health insight"""
        query = f"""
        INSERT INTO {self.catalog}.{self.schema}.health_insights
        (insight_id, user_id, category, title, summary, detailed_explanation,
         recommendations, severity, confidence_score, llm_model, generated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(query, [
                insight["insight_id"], insight["user_id"],
                insight["category"], insight["title"],
                insight["summary"], insight["detailed_explanation"],
                str(insight.get("recommendations", [])),
                insight["severity"], insight["confidence_score"],
                insight["llm_model"]
            ])
            conn.commit()
            return True
        except Exception as e:
            logger.error(f"Failed to save insight: {e}")
            return False

    def close(self):
        if self._connection:
            self._connection.close()
            self._connection = None


# Singleton instance
databricks_connector = DatabricksMCPConnector()
