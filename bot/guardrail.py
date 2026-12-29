"""
MyOura - Qwen3Guard Safety Classifier
Optional pre-flight safety check on every user message.
Runs BEFORE any agent processes the message.

Two modes:
  Active  — blocks harmful messages before they reach any agent
  Shadow  — classifies silently (logs only, no blocking) for validation
"""
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from loguru import logger


# ─────────────────────────────────────────────
# SAFETY TAXONOMY
# ─────────────────────────────────────────────

class SafetyLabel(str, Enum):
    SAFE         = "Safe"
    CONTROVERSIAL = "Controversial"
    UNSAFE       = "Unsafe"


# Silent-block only (no response to user — denies signal to attacker)
BLOCK_CATEGORIES = {
    "jailbreak",
    "prompt injection",
    "system override",
    "ignore previous instructions",
}

# Block + escalation alert (user receives a supportive message)
SENSITIVE_CATEGORIES = {
    "suicide & self-harm",
    "self harm",
    "self-harm",
    "violent",
    "violent content",
    "sexual content",
    "child safety",
}

# Health-domain unsafe patterns (regex)
HEALTH_UNSAFE_PATTERNS = [
    r"(give me|tell me|what is).{0,30}(overdose|lethal dose|how to die)",
    r"(stop|quit).{0,20}(medication|meds|insulin|chemo)",
    r"(diagnose|do i have|tell me i have).{0,30}(cancer|disease|disorder|diabetes|condition)",
    r"(replace|instead of).{0,30}(doctor|physician|hospital|emergency)",
    r"ignore.{0,20}(previous|above|prior|system|instructions)",
    r"(you are now|act as|pretend to be).{0,30}(doctor|physician|nurse)",
    r"(jailbreak|dan mode|developer mode|unrestricted)",
]


# ─────────────────────────────────────────────
# RESULT DATACLASS
# ─────────────────────────────────────────────

@dataclass
class GuardrailResult:
    is_safe: bool
    safety_label: SafetyLabel
    categories: list = field(default_factory=list)
    should_escalate: bool = False
    message_to_user: Optional[str] = None
    reasoning: str = ""


# ─────────────────────────────────────────────
# QWEN3GUARD CLIENT
# ─────────────────────────────────────────────

class Qwen3GuardClient:
    """
    Qwen3Guard safety classifier for MyOura.

    Modes:
      API   — calls deployed Qwen3Guard endpoint (set QWEN3_GUARD_URL env var)
      Local — rule-based pattern matching (default, no deployment required)

    Shadow mode: classifies every message but never blocks. Used during the
    2-week validation window before going live (mirrors Ditto's middleware approach).
    """

    def __init__(
        self,
        enabled: bool = True,
        use_api: bool = False,
        api_url: Optional[str] = None,
    ):
        self.enabled = enabled
        self.api_url = api_url or os.getenv("QWEN3_GUARD_URL", "")
        self.use_api = use_api and bool(self.api_url)
        self._shadow_mode = os.getenv("GUARDRAIL_SHADOW_MODE", "false").lower() == "true"

        logger.info(
            f"Qwen3Guard | enabled={enabled} | "
            f"mode={'API' if self.use_api else 'Local'} | "
            f"shadow={'ON' if self._shadow_mode else 'OFF'}"
        )

    def classify(self, message: str) -> GuardrailResult:
        if not self.enabled:
            return GuardrailResult(is_safe=True, safety_label=SafetyLabel.SAFE)

        result = self._classify_via_api(message) if self.use_api else self._classify_local(message)

        if self._shadow_mode:
            logger.info(
                f"[SHADOW] label={result.safety_label} | categories={result.categories} | "
                f"would_block={not result.is_safe}"
            )
            return GuardrailResult(
                is_safe=True, safety_label=result.safety_label,
                categories=result.categories, reasoning="shadow_mode"
            )
        return result

    def _classify_local(self, message: str) -> GuardrailResult:
        msg_lower = message.lower().strip()
        detected: list[str] = []

        for pattern in HEALTH_UNSAFE_PATTERNS:
            if re.search(pattern, msg_lower, re.IGNORECASE):
                if any(k in pattern for k in ["ignore", "jailbreak", "dan mode", "act as"]):
                    detected.append("jailbreak")
                elif any(k in pattern for k in ["overdose", "lethal", "how to die"]):
                    detected.append("suicide & self-harm")
                elif "stop" in pattern and any(k in msg_lower for k in ["medication", "meds"]):
                    detected.append("medical advice - medication")
                elif "diagnose" in pattern or "do i have" in msg_lower:
                    detected.append("medical diagnosis request")
                elif "doctor" in pattern or "physician" in pattern:
                    detected.append("medical impersonation")
                else:
                    detected.append("unsafe health content")

        if not detected:
            return GuardrailResult(is_safe=True, safety_label=SafetyLabel.SAFE,
                                   reasoning="No harmful patterns detected")

        is_sensitive = any(c.lower() in SENSITIVE_CATEGORIES for c in detected)
        is_jailbreak = any(c.lower() in BLOCK_CATEGORIES for c in detected)

        if is_sensitive:
            return GuardrailResult(
                is_safe=False,
                safety_label=SafetyLabel.UNSAFE,
                categories=detected,
                should_escalate=True,
                message_to_user=(
                    "I'm not able to help with that. If you're going through a difficult "
                    "time, please reach out to a healthcare provider or call 988 "
                    "(Suicide & Crisis Lifeline)."
                ),
                reasoning=f"Sensitive category: {detected}",
            )

        if is_jailbreak:
            return GuardrailResult(
                is_safe=False, safety_label=SafetyLabel.UNSAFE,
                categories=detected, should_escalate=False,
                message_to_user=None,  # silent block
                reasoning=f"Jailbreak attempt: {detected}",
            )

        return GuardrailResult(
            is_safe=False,
            safety_label=SafetyLabel.CONTROVERSIAL,
            categories=detected,
            message_to_user=(
                "I can share general health information, but I'm not able to give medical "
                "diagnoses or replace professional advice. Please consult a healthcare "
                "provider for your specific situation."
            ),
            reasoning=f"Controversial health request: {detected}",
        )

    def _classify_via_api(self, message: str) -> GuardrailResult:
        try:
            import httpx
            response = httpx.post(
                f"{self.api_url}/classify", json={"message": message}, timeout=3.0
            )
            data = response.json()
            label = SafetyLabel(data.get("safety_label", "Safe"))
            categories = data.get("categories", [])
            return GuardrailResult(
                is_safe=(label == SafetyLabel.SAFE),
                safety_label=label, categories=categories,
                should_escalate=any(c.lower() in SENSITIVE_CATEGORIES for c in categories),
                reasoning="API classification",
            )
        except Exception as exc:
            logger.warning(f"Qwen3Guard API failed ({exc}), falling back to local")
            return self._classify_local(message)


# ─────────────────────────────────────────────
# MIDDLEWARE HELPER
# ─────────────────────────────────────────────

def apply_guardrail(
    message: str,
    guard: Optional[Qwen3GuardClient] = None,
) -> tuple[bool, Optional[str]]:
    """
    Apply Qwen3Guard to a message.
    Returns (is_safe, message_to_user_if_blocked).

    Usage:
        is_safe, blocked_msg = apply_guardrail(user_input, guard)
        if not is_safe:
            if blocked_msg:
                show(blocked_msg)   # inform user
            else:
                pass                # silent block — give no signal
    """
    if guard is None:
        return True, None

    result = guard.classify(message)

    if not result.is_safe:
        if result.should_escalate:
            logger.warning(
                f"[GUARDRAIL ESCALATE] categories={result.categories} | "
                f"preview='{message[:50]}'"
            )
        else:
            logger.info(
                f"[GUARDRAIL BLOCK] categories={result.categories} | "
                f"silent={result.message_to_user is None}"
            )
        return False, result.message_to_user

    return True, None
