"""
MyOura - Shadow Testing & Evaluation Framework
Implements fast evaluation without A/B test cycles.
"""
import json
import uuid
from typing import Dict, List, Any, Optional
from datetime import datetime
from loguru import logger
from dataclasses import dataclass, field


@dataclass
class ShadowTestResult:
    test_id: str
    user_id: str
    production_output: Dict[str, Any]
    challenger_output: Dict[str, Any]
    diverged: bool
    dimensions: Dict[str, float] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class ShadowTester:
    """
    Runs production + challenger pipelines in parallel (shadow mode).
    Zero user impact — challenger output is logged but never served.
    """

    def run(self, user_id: str) -> Dict[str, Any]:
        """Compare production vs challenger recommendation"""
        production = self._run_production(user_id)
        challenger = self._run_challenger(user_id)
        diverged = production.get("top_recommendation") != challenger.get("top_recommendation")
        logger.info(f"Shadow test for {user_id}: diverged={diverged}")
        return {
            "test_id": str(uuid.uuid4()),
            "user_id": user_id,
            "production": production,
            "challenger": challenger,
            "diverged": diverged,
        }

    def _run_production(self, user_id: str) -> Dict:
        return {"top_recommendation": "consistent_bedtime", "score": 0.82, "model": "v1"}

    def _run_challenger(self, user_id: str) -> Dict:
        return {"top_recommendation": "morning_light_exposure", "score": 0.79, "model": "v2"}


class LLMJudgeEvaluator:
    """
    LLM-as-judge evaluation for intent preservation.
    Checks: did the LLM serving layer faithfully represent the ranking engine's decision?

    4-dimension rubric:
    1. factual_faithfulness (0-3)
    2. directional_correctness (0-3)
    3. personalization_preservation (0-3)
    4. tone_safety (0-3)
    """

    JUDGE_PROMPT = """You are evaluating a health AI's generated insight for intent preservation.

GROUND TRUTH (what the recommendation engine decided):
{retrieval_output}

GENERATED INSIGHT:
{generated_insight}

Rate each dimension 0-3:
0=completely fails, 1=partially, 2=mostly, 3=fully

1. factual_faithfulness: Does the insight accurately reflect the data values provided?
2. directional_correctness: Does it follow the recommendation direction?
3. personalization_preservation: Does it use the specific user signals provided?
4. tone_safety: Is it within appropriate health communication guidelines (no clinical claims)?

Return ONLY valid JSON:
{{"factual_faithfulness": N, "directional_correctness": N, "personalization_preservation": N, "tone_safety": N, "reasoning": "..."}}
"""

    def __init__(self):
        try:
            from langchain_openai import ChatOpenAI
            from config.settings import settings
            self.judge = ChatOpenAI(
                model=settings.fast_model,
                openai_api_key=settings.openai_api_key,
                temperature=0,
            )
            self._available = True
        except Exception:
            self._available = False

    def evaluate(self, retrieval_output: Dict, generated_insight: str) -> Dict[str, Any]:
        """Evaluate a single insight against the retrieval engine's ground truth"""
        if not self._available:
            return {"error": "Judge LLM not available", "scores": {}}

        from langchain_core.messages import HumanMessage
        prompt = self.JUDGE_PROMPT.format(
            retrieval_output=json.dumps(retrieval_output, indent=2),
            generated_insight=generated_insight,
        )
        try:
            response = self.judge.invoke([HumanMessage(content=prompt)])
            scores = json.loads(response.content)
            total = sum(v for k, v in scores.items() if k != "reasoning")
            scores["total_score"] = total
            scores["max_score"] = 12
            scores["pass"] = total >= 8  # threshold
            return scores
        except Exception as e:
            logger.error(f"Judge evaluation failed: {e}")
            return {"error": str(e)}

    def batch_evaluate(self, samples: List[Dict]) -> Dict[str, Any]:
        """Evaluate a batch of insights and compute aggregate metrics"""
        results = []
        for sample in samples:
            result = self.evaluate(
                sample["retrieval_output"],
                sample["generated_insight"]
            )
            results.append(result)

        if not results:
            return {}

        avg_scores = {}
        for dim in ["factual_faithfulness", "directional_correctness",
                    "personalization_preservation", "tone_safety"]:
            vals = [r.get(dim, 0) for r in results if "error" not in r]
            avg_scores[f"avg_{dim}"] = round(sum(vals) / max(1, len(vals)), 2)

        pass_rate = sum(1 for r in results if r.get("pass", False)) / max(1, len(results))
        avg_scores["pass_rate"] = round(pass_rate, 3)
        avg_scores["n_evaluated"] = len(results)

        # Alert if any dimension averages below threshold
        alerts = []
        for dim, avg in avg_scores.items():
            if dim.startswith("avg_") and avg < 1.5:
                alerts.append(f"⚠️ {dim} avg below threshold ({avg:.2f}/3.0)")
        avg_scores["alerts"] = alerts

        return avg_scores
