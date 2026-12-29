"""
MyOura - Explore Tab Catalog & Session Recommendation Model
Full catalog of guided sessions across Meditate, Breathe, Sleep, and Learn categories.
Mirrors Oura's Explore tab with physiological-state-aware recommendation scoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Any
from enum import Enum


# ─────────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────────

class ExploreCategory(str, Enum):
    MEDITATE = "meditate"
    BREATHE = "breathe"
    SLEEP = "sleep"
    LEARN = "learn"


class SessionIntent(str, Enum):
    AWAKEN = "awaken"
    FOCUS = "focus"
    RELAX = "relax"
    RESET = "reset"
    UNWIND_FOR_SLEEP = "unwind_for_sleep"
    EDUCATION = "education"


class SessionType(str, Enum):
    MEDITATION = "meditation"
    BREATHING = "breathing"
    SLEEP_STORY = "sleep_story"
    SLEEP_MEDITATION = "sleep_meditation"
    VIDEO = "video"


class ContentProvider(str, Enum):
    OURA = "oura"
    HEADSPACE = "headspace"


# ─────────────────────────────────────────────
# SESSION DATA MODEL
# ─────────────────────────────────────────────

@dataclass
class ExploreSession:
    """A single guided session in the Explore catalog"""
    session_id: str
    title: str
    category: ExploreCategory
    session_type: SessionType
    duration_minutes: int
    provider: ContentProvider = ContentProvider.OURA
    intents: List[SessionIntent] = field(default_factory=list)
    description: str = ""
    # Physiological signals this session addresses
    targets: List[str] = field(default_factory=list)  # hrv, sleep_debt, stress, focus
    # Expected post-session biometric impact (direction)
    hrv_impact: Literal["increase", "neutral", "variable"] = "neutral"
    rhr_impact: Literal["decrease", "neutral", "variable"] = "neutral"
    stress_impact: Literal["decrease", "neutral", "variable"] = "neutral"
    sleep_onset_impact: Literal["faster", "neutral", "variable"] = "neutral"


# ─────────────────────────────────────────────
# FULL SESSION CATALOG (sourced from Oura Explore tab)
# ─────────────────────────────────────────────

EXPLORE_CATALOG: List[ExploreSession] = [

    # ── MEDITATE ────────────────────────────────────────────────────────────
    ExploreSession("med_001", "Unguided Session", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 3, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.RESET],
        "Open meditation with no guidance — your own space and pace.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_002", "21 Breaths", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 8, ContentProvider.OURA,
        [SessionIntent.RESET, SessionIntent.RELAX],
        "Counting breath cycles to anchor attention and calm the nervous system.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_003", "Access Your Calm", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 5, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.UNWIND_FOR_SLEEP],
        "Short guided session to access deep calm quickly.",
        targets=["stress", "sleep_onset"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("med_004", "Beach Getaway", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 8, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.RESET],
        "Visualisation meditation set on a tranquil beach.",
        targets=["stress", "mood"],
        stress_impact="decrease"),

    ExploreSession("med_005", "Beat Burnout", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 3, ContentProvider.HEADSPACE,
        [SessionIntent.RESET],
        "Quick Headspace session to interrupt burnout cycles.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_006", "Body Scan", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 3, ContentProvider.HEADSPACE,
        [SessionIntent.RELAX, SessionIntent.UNWIND_FOR_SLEEP],
        "Progressive body scan from head to toe to release tension.",
        targets=["stress", "sleep_onset", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("med_007", "Calm Body Calm Mind", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 7, ContentProvider.HEADSPACE,
        [SessionIntent.RELAX],
        "Physical relaxation paired with mental stillness.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_008", "Cultivating Gratitude", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 17, ContentProvider.OURA,
        [SessionIntent.AWAKEN, SessionIntent.RESET],
        "Gratitude practice to reframe mindset and boost mood.",
        targets=["mood", "stress"],
        stress_impact="decrease"),

    ExploreSession("med_009", "Deep Listening", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 5, ContentProvider.OURA,
        [SessionIntent.FOCUS, SessionIntent.RELAX],
        "Guided awareness of sound to anchor present-moment attention.",
        targets=["focus", "stress"],
        stress_impact="decrease"),

    ExploreSession("med_010", "Destress", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 10, ContentProvider.HEADSPACE,
        [SessionIntent.RESET, SessionIntent.RELAX],
        "Headspace session designed to reduce physiological stress markers.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_011", "Dissolve Into Sleep", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 5, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Body-relaxation meditation to ease into sleep.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("med_012", "Energy Reset", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 27, ContentProvider.OURA,
        [SessionIntent.RESET, SessionIntent.AWAKEN],
        "Longer session to fully reset mental and physical energy.",
        targets=["stress", "mood", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_013", "Evening Reflection", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 7, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RELAX],
        "End-of-day reflection practice to process and release.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("med_014", "Feeling Better When Unwell", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 7, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.RESET],
        "Gentle session for when you're under the weather.",
        targets=["stress", "hrv"],
        hrv_impact="variable", stress_impact="decrease"),

    ExploreSession("med_015", "Feeling Overwhelmed", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 4, ContentProvider.OURA,
        [SessionIntent.RESET, SessionIntent.RELAX],
        "Quick grounding session when you feel overwhelmed.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_016", "Inner Strength", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 22, ContentProvider.OURA,
        [SessionIntent.AWAKEN, SessionIntent.FOCUS],
        "Longer session to build resilience and inner confidence.",
        targets=["stress", "mood", "focus"],
        stress_impact="decrease"),

    ExploreSession("med_017", "Insight and Creativity", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 9, ContentProvider.OURA,
        [SessionIntent.FOCUS, SessionIntent.AWAKEN],
        "Open awareness practice to stimulate insight and creativity.",
        targets=["focus", "mood"],
        stress_impact="neutral"),

    ExploreSession("med_018", "Keeping Focus", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 8, ContentProvider.OURA,
        [SessionIntent.FOCUS],
        "Concentration practice to sustain attention and mental clarity.",
        targets=["focus", "stress"],
        stress_impact="decrease"),

    ExploreSession("med_019", "Letting Go", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 10, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.RESET],
        "Release attachment and reduce rumination.",
        targets=["stress", "sleep_onset", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("med_020", "Managing Anxious Moments", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 7, ContentProvider.HEADSPACE,
        [SessionIntent.RESET, SessionIntent.RELAX],
        "Headspace session to navigate anxiety with mindfulness tools.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_021", "Meditation for Anxiety", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 9, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.RESET],
        "Dedicated practice for anxiety relief and nervous system regulation.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_022", "Mindful Meditation", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 10, ContentProvider.OURA,
        [SessionIntent.FOCUS, SessionIntent.RELAX],
        "Classic mindfulness of breath to build present-moment awareness.",
        targets=["stress", "focus", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_023", "Mood Elevation", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 22, ContentProvider.OURA,
        [SessionIntent.AWAKEN, SessionIntent.RESET],
        "Longer session to lift mood and cultivate positive states.",
        targets=["mood", "stress"],
        stress_impact="decrease"),

    ExploreSession("med_024", "Navigating Stress", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 7, ContentProvider.OURA,
        [SessionIntent.RESET, SessionIntent.RELAX],
        "Practical tools for working with stress in real time.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("med_025", "Peaceful Sleep", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 28, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Extended session to gently guide you into deep, peaceful sleep.",
        targets=["sleep_onset", "sleep_debt", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("med_026", "Relax Your Mind", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 3, ContentProvider.HEADSPACE,
        [SessionIntent.RELAX, SessionIntent.RESET],
        "Quick Headspace reset to quiet mental chatter.",
        targets=["stress"],
        stress_impact="decrease"),

    ExploreSession("med_027", "Start the Day with Intention", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 4, ContentProvider.OURA,
        [SessionIntent.AWAKEN, SessionIntent.FOCUS],
        "Morning intention-setting to align focus for the day ahead.",
        targets=["focus", "mood"],
        stress_impact="neutral"),

    ExploreSession("med_028", "Steady Your Mind", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 8, ContentProvider.OURA,
        [SessionIntent.FOCUS, SessionIntent.RELAX],
        "Stabilising practice for an unsettled or scattered mind.",
        targets=["stress", "focus"],
        stress_impact="decrease"),

    ExploreSession("med_029", "Stress and Sleep", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 15, ContentProvider.HEADSPACE,
        [SessionIntent.RELAX, SessionIntent.UNWIND_FOR_SLEEP],
        "Headspace session bridging stress reduction and sleep preparation.",
        targets=["stress", "sleep_onset", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("med_030", "The Art of Concentration", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 5, ContentProvider.OURA,
        [SessionIntent.FOCUS],
        "Single-pointed concentration technique.",
        targets=["focus"],
        stress_impact="neutral"),

    ExploreSession("med_031", "Unwind with Gratitude", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 5, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RELAX],
        "Evening gratitude practice to release the day and invite sleep.",
        targets=["sleep_onset", "mood"],
        sleep_onset_impact="faster"),

    ExploreSession("med_032", "Unwind with Intention", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 6, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RELAX],
        "Intentional winding-down practice for a smoother sleep transition.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("med_033", "Visualize Well-Being", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 10, ContentProvider.HEADSPACE,
        [SessionIntent.RELAX, SessionIntent.AWAKEN],
        "Guided visualisation to reinforce positive health states.",
        targets=["mood", "stress"],
        stress_impact="decrease"),

    ExploreSession("med_034", "Walking in Nature", ExploreCategory.MEDITATE,
        SessionType.MEDITATION, 10, ContentProvider.HEADSPACE,
        [SessionIntent.AWAKEN, SessionIntent.RESET],
        "Mindful walking meditation set in a natural landscape.",
        targets=["stress", "mood"],
        stress_impact="decrease"),

    # ── BREATHE ────────────────────────────────────────────────────────────
    ExploreSession("brth_001", "5 Mindful Breaths", ExploreCategory.BREATHE,
        SessionType.BREATHING, 2, ContentProvider.OURA,
        [SessionIntent.RESET],
        "Ultra-short reset: five conscious breaths to return to baseline.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("brth_002", "Box Breathing", ExploreCategory.BREATHE,
        SessionType.BREATHING, 7, ContentProvider.OURA,
        [SessionIntent.RESET, SessionIntent.RELAX],
        "4-4-4-4 box breathing protocol proven to activate the parasympathetic nervous system.",
        targets=["stress", "hrv", "focus"],
        hrv_impact="increase", rhr_impact="decrease", stress_impact="decrease"),

    ExploreSession("brth_003", "Breathe Stress Away", ExploreCategory.BREATHE,
        SessionType.BREATHING, 4, ContentProvider.HEADSPACE,
        [SessionIntent.RESET, SessionIntent.RELAX],
        "Headspace breathing protocol to rapidly reduce perceived stress.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("brth_004", "Breathing to Release", ExploreCategory.BREATHE,
        SessionType.BREATHING, 6, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.UNWIND_FOR_SLEEP],
        "Extended exhalation pattern to release tension and lower arousal.",
        targets=["stress", "sleep_onset", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("brth_005", "Counting Breaths", ExploreCategory.BREATHE,
        SessionType.BREATHING, 7, ContentProvider.OURA,
        [SessionIntent.FOCUS, SessionIntent.RELAX],
        "Counting each breath cycle to anchor a wandering mind.",
        targets=["focus", "stress"],
        stress_impact="decrease"),

    ExploreSession("brth_006", "De-Stress and Refresh", ExploreCategory.BREATHE,
        SessionType.BREATHING, 7, ContentProvider.OURA,
        [SessionIntent.RESET],
        "Combination of breath techniques to de-stress and refresh energy.",
        targets=["stress", "hrv", "mood"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("brth_007", "Deep Breathing into the Day", ExploreCategory.BREATHE,
        SessionType.BREATHING, 4, ContentProvider.OURA,
        [SessionIntent.AWAKEN],
        "Morning diaphragmatic breathing to oxygenate and energise.",
        targets=["focus", "mood"],
        stress_impact="neutral"),

    ExploreSession("brth_008", "Deep Breaths", ExploreCategory.BREATHE,
        SessionType.BREATHING, 5, ContentProvider.HEADSPACE,
        [SessionIntent.RELAX, SessionIntent.RESET],
        "Headspace-guided deep belly breathing for rapid calm.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("brth_009", "Exhale Into Peace", ExploreCategory.BREATHE,
        SessionType.BREATHING, 5, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.UNWIND_FOR_SLEEP],
        "Extended exhale focus to shift from sympathetic to parasympathetic state.",
        targets=["stress", "sleep_onset", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("brth_010", "Exploring Your Breath", ExploreCategory.BREATHE,
        SessionType.BREATHING, 12, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.FOCUS],
        "Deeper breath awareness practice — notice rhythm, texture, depth.",
        targets=["focus", "stress"],
        stress_impact="decrease"),

    ExploreSession("brth_011", "Golden Thread Meditation", ExploreCategory.BREATHE,
        SessionType.BREATHING, 6, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.UNWIND_FOR_SLEEP],
        "Visualise each exhale as a golden thread connecting to deep peace.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("brth_012", "Letting Go of Your Day", ExploreCategory.BREATHE,
        SessionType.BREATHING, 5, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RELAX],
        "Evening breath practice to release work and worries before sleep.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("brth_013", "Mindful Breathing", ExploreCategory.BREATHE,
        SessionType.BREATHING, 4, ContentProvider.OURA,
        [SessionIntent.FOCUS, SessionIntent.RELAX],
        "Pure breath awareness — no technique, just noticing.",
        targets=["focus", "stress"],
        stress_impact="decrease"),

    ExploreSession("brth_014", "Morning Awareness", ExploreCategory.BREATHE,
        SessionType.BREATHING, 8, ContentProvider.OURA,
        [SessionIntent.AWAKEN, SessionIntent.FOCUS],
        "Morning breathing to build body awareness and set alertness.",
        targets=["focus", "mood"],
        stress_impact="neutral"),

    ExploreSession("brth_015", "Natural Breathing", ExploreCategory.BREATHE,
        SessionType.BREATHING, 15, ContentProvider.OURA,
        [SessionIntent.RELAX],
        "Longer unstructured breath awareness for deep relaxation.",
        targets=["stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease"),

    ExploreSession("brth_016", "One Percent Better", ExploreCategory.BREATHE,
        SessionType.BREATHING, 9, ContentProvider.HEADSPACE,
        [SessionIntent.AWAKEN, SessionIntent.FOCUS],
        "Headspace session on incremental improvement through breathwork.",
        targets=["focus", "mood"],
        stress_impact="neutral"),

    ExploreSession("brth_017", "Restful Breathing", ExploreCategory.BREATHE,
        SessionType.BREATHING, 5, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.UNWIND_FOR_SLEEP],
        "Slow, low breathing rate (4-6 breaths/min) for maximum parasympathetic activation.",
        targets=["hrv", "sleep_onset", "stress"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("brth_018", "Soothing Breath", ExploreCategory.BREATHE,
        SessionType.BREATHING, 6, ContentProvider.OURA,
        [SessionIntent.RELAX, SessionIntent.UNWIND_FOR_SLEEP],
        "Soft, gentle breathing rhythm for a soothing wind-down.",
        targets=["stress", "sleep_onset"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    # ── SLEEP ──────────────────────────────────────────────────────────────
    ExploreSession("slp_001", "A Restful Place", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 18, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Guided journey to a peaceful personal sanctuary.",
        targets=["sleep_onset", "sleep_debt"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_002", "A Walk to the Cottage", ExploreCategory.SLEEP,
        SessionType.SLEEP_STORY, 25, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "A gentle countryside walk story to lull you into sleep.",
        targets=["sleep_onset"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_003", "Beautiful Dreams", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 13, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Short pre-sleep meditation to invite restful, dream-rich sleep.",
        targets=["sleep_onset", "rem_quality"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_004", "Breath and Relaxation", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 15, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RELAX],
        "Combining breath techniques with progressive muscle relaxation.",
        targets=["sleep_onset", "stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_005", "Bruce and the Spider", ExploreCategory.SLEEP,
        SessionType.SLEEP_STORY, 7, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Short bedtime story about perseverance and calm.",
        targets=["sleep_onset"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_006", "Cozy and Content", ExploreCategory.SLEEP,
        SessionType.SLEEP_STORY, 37, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Long, comforting story for those nights when you need more time to unwind.",
        targets=["sleep_onset"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_007", "Deep Sleep Visualization", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 26, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Guided visual journey into the depths of restful sleep.",
        targets=["sleep_onset", "sleep_debt", "deep_sleep"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_008", "East of the Sun and West of the Moon", ExploreCategory.SLEEP,
        SessionType.SLEEP_STORY, 24, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Classic Norwegian fairy tale adapted as a sleep story.",
        targets=["sleep_onset"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_009", "Exploring Awareness", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 23, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RELAX],
        "Expansive awareness meditation to release boundaries before sleep.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_010", "Finding Calm Through Kindness", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 27, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RELAX],
        "Loving-kindness meditation adapted for sleep preparation.",
        targets=["sleep_onset", "mood", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_011", "Full Body Relaxation", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 22, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Systematic relaxation from feet to crown for total body release.",
        targets=["sleep_onset", "stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_012", "Goodnight", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 10, ContentProvider.HEADSPACE,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Headspace's signature sleep meditation to close the day.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_013", "Guided Relaxation", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 31, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Extended guided relaxation for those with significant sleep difficulty.",
        targets=["sleep_onset", "sleep_debt", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_014", "Let Go of the Workday", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 10, ContentProvider.HEADSPACE,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RELAX],
        "Headspace session to mentally clock out and transition to rest.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_015", "Letting Go and Drifting Off", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 17, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Progressive release of thoughts and body tension on the way to sleep.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_016", "Mind and Body Reset", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 24, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RESET],
        "Complete mental and physical reset for nights after tough days.",
        targets=["sleep_onset", "stress", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_017", "One Small Step", ExploreCategory.SLEEP,
        SessionType.SLEEP_STORY, 29, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "An inspiring story of a long journey taken one step at a time.",
        targets=["sleep_onset"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_018", "Quiet Your Mind Into Sleep", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 8, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Short and effective technique to stop racing thoughts at bedtime.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_019", "Release the Day", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 18, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP, SessionIntent.RELAX],
        "Ritual practice of releasing everything from the day before sleep.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_020", "Restful Sleep", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 23, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Deeply restorative guided meditation for sleep quality improvement.",
        targets=["sleep_onset", "deep_sleep", "hrv"],
        hrv_impact="increase", stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_021", "Rockabye Railway", ExploreCategory.SLEEP,
        SessionType.SLEEP_STORY, 28, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "A hypnotic train journey story through scenic dreamscapes.",
        targets=["sleep_onset"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_022", "Settling In and Dozing Off", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 22, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Gradual settling practice that meets you where you are.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    ExploreSession("slp_023", "Simple Slumber", ExploreCategory.SLEEP,
        SessionType.SLEEP_STORY, 29, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "An unhurried story about simple pleasures and restful nights.",
        targets=["sleep_onset"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_024", "The Coastal Walk to Babbacombe", ExploreCategory.SLEEP,
        SessionType.SLEEP_STORY, 24, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "A scenic Devon coastal walk narrated to ease you into sleep.",
        targets=["sleep_onset"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_025", "The Heart of the Forest", ExploreCategory.SLEEP,
        SessionType.SLEEP_STORY, 10, ContentProvider.OURA,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Short story set deep in an ancient forest.",
        targets=["sleep_onset"],
        sleep_onset_impact="faster"),

    ExploreSession("slp_026", "Unwind Before Bed", ExploreCategory.SLEEP,
        SessionType.SLEEP_MEDITATION, 12, ContentProvider.HEADSPACE,
        [SessionIntent.UNWIND_FOR_SLEEP],
        "Headspace's pre-sleep wind-down routine.",
        targets=["sleep_onset", "stress"],
        stress_impact="decrease", sleep_onset_impact="faster"),

    # ── LEARN ──────────────────────────────────────────────────────────────
    ExploreSession("lrn_001", "Activity Score", ExploreCategory.LEARN,
        SessionType.VIDEO, 1, ContentProvider.OURA,
        [SessionIntent.EDUCATION],
        "How Oura calculates your daily Activity Score from movement and calorie data.",
        targets=["education"]),

    ExploreSession("lrn_002", "Readiness Score", ExploreCategory.LEARN,
        SessionType.VIDEO, 1, ContentProvider.OURA,
        [SessionIntent.EDUCATION],
        "Understanding your Readiness Score: HRV, sleep, temperature, and resting HR.",
        targets=["education"]),

    ExploreSession("lrn_003", "Sleep Score", ExploreCategory.LEARN,
        SessionType.VIDEO, 1, ContentProvider.OURA,
        [SessionIntent.EDUCATION],
        "How your Sleep Score is computed from sleep stages, efficiency, and timing.",
        targets=["education"]),

    ExploreSession("lrn_004", "Welcome to Oura", ExploreCategory.LEARN,
        SessionType.VIDEO, 1, ContentProvider.OURA,
        [SessionIntent.EDUCATION],
        "Orientation to the Oura Ring and how to get the most from your data.",
        targets=["education"]),

    ExploreSession("lrn_005", "Why Sleep Matters", ExploreCategory.LEARN,
        SessionType.VIDEO, 1, ContentProvider.OURA,
        [SessionIntent.EDUCATION],
        "The science of sleep: why consistent, deep sleep is the foundation of health.",
        targets=["education"]),
]

# Index by ID for O(1) lookup
CATALOG_BY_ID: Dict[str, ExploreSession] = {s.session_id: s for s in EXPLORE_CATALOG}

# Index by category
CATALOG_BY_CATEGORY: Dict[ExploreCategory, List[ExploreSession]] = {
    cat: [s for s in EXPLORE_CATALOG if s.category == cat]
    for cat in ExploreCategory
}


# ─────────────────────────────────────────────
# SESSION RECOMMENDATION ENGINE
# ─────────────────────────────────────────────

@dataclass
class SessionRecommendationScore:
    session: ExploreSession
    score: float
    reasons: List[str]


def recommend_sessions(
    user_physio: Dict[str, Any],
    category: Optional[ExploreCategory] = None,
    intent_filter: Optional[SessionIntent] = None,
    top_k: int = 5,
    max_duration_minutes: Optional[int] = None,
) -> List[SessionRecommendationScore]:
    """
    Recommend Explore sessions based on current physiological state.

    Scoring logic:
    - High stress/low HRV → prefer Breathe + stress-targeting sessions
    - High sleep debt      → prefer Sleep sessions + unwind-for-sleep intent
    - Low readiness        → prefer short, low-effort sessions
    - Morning chronotype   → prefer Awaken/Focus intents
    - Evening chronotype   → prefer Unwind/Relax intents
    """
    pool = EXPLORE_CATALOG if category is None else CATALOG_BY_CATEGORY.get(category, [])

    if intent_filter:
        pool = [s for s in pool if intent_filter in s.intents]

    if max_duration_minutes:
        pool = [s for s in pool if s.duration_minutes <= max_duration_minutes]

    hrv_pct = user_physio.get("hrv_pct_change_7d", 0.0)
    sleep_debt = user_physio.get("sleep_debt_7d", 0.0)
    readiness = user_physio.get("readiness_ema", 75.0)
    stress_score = user_physio.get("avg_stress_7d", 40.0)
    sleep_score = user_physio.get("sleep_score_ema", 75.0)
    time_of_day = user_physio.get("time_of_day", "evening")  # morning / afternoon / evening / night

    scored: List[SessionRecommendationScore] = []

    for session in pool:
        score = 0.5
        reasons: List[str] = []

        # HRV declining → boost breathing/stress sessions
        if hrv_pct < -0.10 and "hrv" in session.targets:
            score += 0.25
            reasons.append(f"HRV is {abs(hrv_pct)*100:.0f}% below baseline — {session.title} helps restore it")

        # High sleep debt → boost sleep & unwind sessions
        if sleep_debt > 1.5 and "sleep_onset" in session.targets:
            score += 0.20
            reasons.append(f"{sleep_debt:.1f}h sleep debt — this session supports faster sleep onset")

        if sleep_debt > 2.0 and "sleep_debt" in session.targets:
            score += 0.10

        # Low readiness → prefer short sessions
        if readiness < 65:
            if session.duration_minutes <= 10:
                score += 0.15
                reasons.append("Low readiness — short sessions are easiest to complete")
            elif session.duration_minutes > 20:
                score -= 0.10

        # High stress → strongly boost stress-targeting sessions
        if stress_score > 60 and "stress" in session.targets:
            score += 0.20
            reasons.append(f"Elevated stress — {session.title} targets stress reduction")

        # Poor sleep → boost sleep quality targets
        if sleep_score < 70 and "deep_sleep" in session.targets:
            score += 0.15
            reasons.append("Sleep quality below average — deep sleep support prioritised")

        # Time-of-day alignment
        if time_of_day in ("morning",) and SessionIntent.AWAKEN in session.intents:
            score += 0.10
            reasons.append("Morning session — aligned with Awaken intent")
        elif time_of_day in ("evening", "night") and SessionIntent.UNWIND_FOR_SLEEP in session.intents:
            score += 0.15
            reasons.append("Evening session — aligned with Unwind for Sleep intent")
        elif time_of_day in ("afternoon",) and SessionIntent.RESET in session.intents:
            score += 0.10
            reasons.append("Afternoon reset opportunity")

        # Headspace premium content slight boost (high-quality content)
        if session.provider == ContentProvider.HEADSPACE:
            score += 0.05

        if not reasons:
            reasons.append("General wellness recommendation")

        scored.append(SessionRecommendationScore(
            session=session,
            score=round(min(1.0, score), 4),
            reasons=reasons,
        ))

    scored.sort(key=lambda x: x.score, reverse=True)
    return scored[:top_k]


# ─────────────────────────────────────────────
# POST-SESSION BIOMETRIC IMPACT MODEL
# ─────────────────────────────────────────────

@dataclass
class PostSessionImpact:
    """Expected physiological impact from completing a session"""
    session_id: str
    expected_hrv_delta_pct: float     # expected % change in HRV
    expected_rhr_delta_bpm: float     # expected bpm change in resting HR
    expected_stress_delta: float      # expected change in stress score (0-100)
    expected_sleep_latency_delta_min: float  # expected change in sleep onset latency (min)
    confidence: float                 # 0-1 model confidence
    evidence_base: str                # citation / basis


def estimate_post_session_impact(session: ExploreSession) -> PostSessionImpact:
    """
    Estimate physiological impact of completing a session.
    Based on published breathwork / mindfulness research:
    - Box breathing: HRV +8-12% within session (Russo et al., 2017)
    - 10-min mindfulness: HRV +5-8% (Wielgosz et al., 2019)
    - Body scan: sleep latency -4-7min (Ong et al., 2014)
    """
    hrv_delta = 0.0
    rhr_delta = 0.0
    stress_delta = 0.0
    sleep_latency_delta = 0.0
    confidence = 0.55
    evidence = "General wellness estimate"

    if session.session_type == SessionType.BREATHING:
        if "box_breathing" in session.session_id or session.title == "Box Breathing":
            hrv_delta = 0.10
            rhr_delta = -2.0
            stress_delta = -8.0
            confidence = 0.82
            evidence = "Russo et al. (2017): 6 breaths/min increases HRV 10% within session"
        else:
            hrv_delta = 0.05
            rhr_delta = -1.0
            stress_delta = -5.0
            confidence = 0.70
            evidence = "Telles et al. (2013): slow breathing improves HRV within 10 min"
        if session.sleep_onset_impact == "faster":
            sleep_latency_delta = -4.0

    elif session.session_type == SessionType.MEDITATION:
        hrv_delta = 0.05
        stress_delta = -6.0
        confidence = 0.68
        evidence = "Wielgosz et al. (2019): mindfulness increases HRV 5-8%"
        if session.duration_minutes >= 15:
            hrv_delta = 0.08
            confidence = 0.72
        if session.sleep_onset_impact == "faster":
            sleep_latency_delta = -5.0
            evidence += "; Ong et al. (2014): mindfulness reduces sleep latency 4-7min"

    elif session.session_type in (SessionType.SLEEP_MEDITATION, SessionType.SLEEP_STORY):
        sleep_latency_delta = -6.0
        stress_delta = -4.0
        confidence = 0.65
        evidence = "Harvey et al. (2014): pre-sleep relaxation reduces latency 6-8min"

    return PostSessionImpact(
        session_id=session.session_id,
        expected_hrv_delta_pct=round(hrv_delta, 3),
        expected_rhr_delta_bpm=round(rhr_delta, 2),
        expected_stress_delta=round(stress_delta, 1),
        expected_sleep_latency_delta_min=round(sleep_latency_delta, 1),
        confidence=confidence,
        evidence_base=evidence,
    )


def record_session_outcome(
    session_id: str,
    user_id: str,
    pre_metrics: Dict[str, float],
    post_metrics: Dict[str, float],
) -> Dict[str, Any]:
    """
    Compare pre/post biometrics from Oura ring after a session.
    Returns observed vs expected impact for feedback loop.
    """
    session = CATALOG_BY_ID.get(session_id)
    if not session:
        return {"error": f"Unknown session_id: {session_id}"}

    expected = estimate_post_session_impact(session)

    observed_hrv_delta = (
        (post_metrics.get("hrv_rmssd", 0) - pre_metrics.get("hrv_rmssd", 1))
        / max(1, pre_metrics.get("hrv_rmssd", 1))
    )
    observed_rhr_delta = post_metrics.get("resting_hr", 0) - pre_metrics.get("resting_hr", 0)
    observed_stress_delta = post_metrics.get("stress_score", 0) - pre_metrics.get("stress_score", 0)

    return {
        "session_id": session_id,
        "user_id": user_id,
        "session_title": session.title,
        "observed": {
            "hrv_delta_pct": round(observed_hrv_delta, 3),
            "rhr_delta_bpm": round(observed_rhr_delta, 2),
            "stress_delta": round(observed_stress_delta, 1),
        },
        "expected": {
            "hrv_delta_pct": expected.expected_hrv_delta_pct,
            "rhr_delta_bpm": expected.expected_rhr_delta_bpm,
            "stress_delta": expected.expected_stress_delta,
        },
        "outcome_matched_expectation": (
            abs(observed_hrv_delta - expected.expected_hrv_delta_pct) < 0.10
        ),
        "evidence_base": expected.evidence_base,
    }
