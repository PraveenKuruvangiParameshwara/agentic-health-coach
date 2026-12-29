"""
MyOura — Interview Deck  (v3 — visually rich · 11 slides)
Every slide now uses: large metric callouts, colour chips for every key term,
numbered step circles, section-header bars, and stat boxes.
New dedicated Bot / Qwen3Guard slide added as slide 7.

Run:  uv run python scripts/build_slides.py
Open: double-click .pptx → Keynote / PowerPoint
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import os

# ── Palette ───────────────────────────────────────────────────────────────────
BG      = RGBColor(0x0D, 0x11, 0x1C)   # deep navy
SURFACE = RGBColor(0x14, 0x1C, 0x2E)
LIFT    = RGBColor(0x1C, 0x26, 0x3E)
TEAL    = RGBColor(0x5B, 0xBF, 0xB5)
BLUE    = RGBColor(0x4A, 0x90, 0xD9)
PURPLE  = RGBColor(0x9B, 0x7E, 0xCC)
AMBER   = RGBColor(0xC8, 0x95, 0x3A)
RED     = RGBColor(0xE0, 0x70, 0x70)
GREEN   = RGBColor(0x4C, 0xBB, 0x6E)
ORANGE  = RGBColor(0xE0, 0x85, 0x30)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT   = RGBColor(0xDD, 0xE3, 0xF0)
MUTED   = RGBColor(0x7A, 0x90, 0xB0)
DIMMED  = RGBColor(0x3A, 0x4A, 0x62)

W = Inches(13.33)
H = Inches(7.5)


# ══════════════════════════════════════════════════════════════════════════════
# PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════════

def _prs():
    p = Presentation()
    p.slide_width  = W
    p.slide_height = H
    return p

def _slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])   # blank

def rect(slide, l, t, w, h, fill=BG, line=None, rnd=False):
    sh = slide.shapes.add_shape(5 if rnd else 1, l, t, w, h)
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line:
        sh.line.color.rgb = line; sh.line.width = Pt(1.2)
    else:
        sh.line.fill.background()
    return sh

def circle(slide, cx, cy, r, fill=TEAL, line=None, line_w=Pt(1)):
    sh = slide.shapes.add_shape(9, cx - r // 2, cy - r // 2, r, r)
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line:
        sh.line.color.rgb = line; sh.line.width = line_w
    else:
        sh.line.fill.background()
    return sh

def txt(slide, text, l, t, w, h,
        size=Pt(13), bold=False, color=LIGHT,
        align=PP_ALIGN.LEFT, italic=False, wrap=True):
    tb = slide.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame; tf.word_wrap = wrap
    p  = tf.paragraphs[0]; p.alignment = align
    r  = p.add_run()
    r.text = text; r.font.size = size; r.font.bold = bold
    r.font.color.rgb = color; r.font.italic = italic
    return tb

def chip(slide, text, l, t, w=Inches(1.8), h=Inches(0.3), fill=TEAL, text_color=None):
    rect(slide, l, t, w, h, fill=fill, rnd=True)
    fc = text_color or BG
    txt(slide, text, l, t + Inches(0.03), w, h,
        size=Pt(9), bold=True, color=fc, align=PP_ALIGN.CENTER)

def callout(slide, label_text, body_text, l, t, w, h, accent=TEAL):
    rect(slide, l, t, w, h, fill=LIFT)
    rect(slide, l, t, Inches(0.045), h, fill=accent)
    txt(slide, label_text, l + Inches(0.1), t + Inches(0.07), w - Inches(0.15), Inches(0.25),
        size=Pt(9), bold=True, color=accent)
    txt(slide, body_text, l + Inches(0.1), t + Inches(0.32), w - Inches(0.15), h - Inches(0.36),
        size=Pt(11), color=LIGHT, wrap=True)

def slide_num(slide, n, total=11):
    txt(slide, f"{n:02d} / {total}", W - Inches(0.75), H - Inches(0.38),
        Inches(0.65), Inches(0.3), size=Pt(9), color=DIMMED, align=PP_ALIGN.RIGHT)

def page_header(slide, eyebrow, title, subtitle="", accent=TEAL):
    rect(slide, 0, 0, W, H, fill=BG)
    rect(slide, 0, 0, W, Inches(0.055), fill=accent)
    txt(slide, eyebrow.upper(), Inches(0.5), Inches(0.18), Inches(10), Inches(0.25),
        size=Pt(9), bold=True, color=accent)
    txt(slide, title, Inches(0.5), Inches(0.42), Inches(11.5), Inches(0.75),
        size=Pt(28), bold=True, color=WHITE)
    if subtitle:
        txt(slide, subtitle, Inches(0.5), Inches(1.15), Inches(12.3), Inches(0.35),
            size=Pt(12), color=MUTED, italic=True)

def arrow_label(slide, text, l, t, color=MUTED):
    txt(slide, "→", l, t, Inches(0.32), Inches(0.32),
        size=Pt(18), color=color, align=PP_ALIGN.CENTER)
    if text:
        txt(slide, text, l - Inches(0.05), t + Inches(0.28), Inches(0.45), Inches(0.25),
            size=Pt(8), color=color, align=PP_ALIGN.CENTER)

def arrow_v(slide, l, t, length, color=MUTED):
    body = slide.shapes.add_shape(1, l + Inches(0.03), t, Pt(2), length)
    body.fill.solid(); body.fill.fore_color.rgb = color; body.line.fill.background()
    head = slide.shapes.add_shape(5, l, t + length - Inches(0.15), Inches(0.18), Inches(0.15))
    head.fill.solid(); head.fill.fore_color.rgb = color; head.line.fill.background()


# ── New visual helpers ────────────────────────────────────────────────────────

def big_metric(slide, value, label, l, t, w=Inches(2.1), h=Inches(1.15), color=TEAL):
    """Large KPI block: big coloured number + small label + coloured top bar."""
    rect(slide, l, t, w, h, fill=SURFACE)
    rect(slide, l, t, w, Inches(0.042), fill=color)
    txt(slide, value, l, t + Inches(0.06), w, Inches(0.68),
        size=Pt(38), bold=True, color=color, align=PP_ALIGN.CENTER)
    txt(slide, label, l, t + Inches(0.74), w, Inches(0.35),
        size=Pt(9), color=MUTED, align=PP_ALIGN.CENTER)

def stat_box(slide, val, lbl, l, t, w=Inches(1.55), h=Inches(0.88), color=TEAL):
    """Compact stat: big value + label."""
    rect(slide, l, t, w, h, fill=LIFT)
    rect(slide, l, t, w, Inches(0.03), fill=color)
    txt(slide, val, l, t + Inches(0.04), w, Inches(0.5),
        size=Pt(24), bold=True, color=color, align=PP_ALIGN.CENTER)
    txt(slide, lbl, l, t + Inches(0.56), w, Inches(0.28),
        size=Pt(8), color=MUTED, align=PP_ALIGN.CENTER)

def step_circle(slide, num_str, l, t, r=Inches(0.4), fill=TEAL):
    """Numbered circle for step indicators."""
    circle(slide, l + r // 2, t + r // 2, r, fill=fill)
    txt(slide, num_str, l, t + Inches(0.04), r, r - Inches(0.05),
        size=Pt(14), bold=True, color=BG, align=PP_ALIGN.CENTER)

def section_bar(slide, text, l, t, w, color=TEAL, h=Inches(0.3)):
    """Full-width solid colour section header bar."""
    rect(slide, l, t, w, h, fill=color)
    txt(slide, text.upper(), l + Inches(0.12), t + Inches(0.04),
        w - Inches(0.2), h - Inches(0.04),
        size=Pt(9), bold=True, color=BG)

def highlight_box(slide, text, l, t, w, h, accent=AMBER):
    """Emphasis box with coloured outline + bold white text."""
    rect(slide, l, t, w, h, fill=LIFT, line=accent)
    txt(slide, text, l + Inches(0.12), t + Inches(0.1),
        w - Inches(0.22), h - Inches(0.15),
        size=Pt(11), bold=True, color=WHITE, wrap=True)

def card(slide, title, body, l, t, w, h, color=TEAL, title_size=Pt(11), body_size=Pt(10)):
    """Card with full-width colour header + body text."""
    rect(slide, l, t, w, h, fill=SURFACE)
    rect(slide, l, t, w, Inches(0.33), fill=color)
    txt(slide, title, l + Inches(0.1), t + Inches(0.05), w - Inches(0.15), Inches(0.25),
        size=title_size, bold=True, color=BG)
    txt(slide, body, l + Inches(0.1), t + Inches(0.4), w - Inches(0.15), h - Inches(0.45),
        size=body_size, color=LIGHT, wrap=True)


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 01 — Cover
# ══════════════════════════════════════════════════════════════════════════════
def s01_cover(prs):
    s = _slide(prs)
    rect(s, 0, 0, W, H, fill=BG)

    # Concentric rings
    cx, cy = W // 2, H // 2 + Inches(0.8)
    for r, lcolor, lw in [
        (Inches(5.6), RGBColor(0x18, 0x28, 0x3C), Pt(0.4)),
        (Inches(4.3), RGBColor(0x1C, 0x32, 0x48), Pt(0.6)),
        (Inches(3.0), RGBColor(0x22, 0x3C, 0x54), Pt(0.8)),
        (Inches(1.8), TEAL,                         Pt(1.6)),
    ]:
        circle(s, cx, cy, r, fill=BG, line=lcolor, line_w=lw)
    circle(s, cx, cy, Inches(0.52), fill=TEAL)

    # Top bar
    rect(s, 0, 0, W, Inches(0.055), fill=TEAL)

    # Title block
    txt(s, "OURA  ·  HEALTH INTELLIGENCE PLATFORM",
        Inches(0.8), Inches(0.22), Inches(11.7), Inches(0.3),
        size=Pt(10), bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    txt(s, "MyOura",
        Inches(0.8), Inches(0.6), Inches(11.7), Inches(1.2),
        size=Pt(76), bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    txt(s, "Modern AI & LLMs meet Classical Recommendation Systems",
        Inches(0.8), Inches(1.78), Inches(11.7), Inches(0.5),
        size=Pt(18), color=LIGHT, align=PP_ALIGN.CENTER)
    rect(s, Inches(5.4), Inches(2.4), Inches(2.5), Pt(2), fill=TEAL)

    # Tech stack chips (row 1)
    tech = ["LangGraph Agents", "ChromaDB RAG", "GBM + KNN", "LSTM + Transformer",
            "Qwen3Guard", "FastAPI", "Streamlit", "Databricks"]
    dx = Inches(0.38)
    for t_item in tech:
        chip(s, t_item, dx, Inches(2.62), w=Inches(1.56), h=Inches(0.27),
             fill=LIFT, text_color=TEAL)
        dx += Inches(1.62)

    # Metric stat row
    metrics = [
        ("10",  "Agents"),
        ("83",  "Explore Sessions"),
        ("7",   "RAG Signals"),
        ("5",   "ML / DL Models"),
        ("4",   "User Model Layers"),
        ("11",  "Databricks Tables"),
        ("87%", "Shadow Pass Rate"),
    ]
    mx = Inches(0.38)
    mw = Inches(1.78)
    for val, lbl in metrics:
        stat_box(s, val, lbl, mx, Inches(3.05), w=mw, h=Inches(0.82), color=TEAL)
        mx += mw + Inches(0.08)

    # Bottom strip
    rect(s, 0, H - Inches(0.72), W, Inches(0.72), fill=SURFACE)
    txt(s, "Praveen Kuruvangiparameshwara  |  Health AI Engineer  |  2025",
        Inches(0.5), H - Inches(0.57), Inches(12.3), Inches(0.4),
        size=Pt(12), color=MUTED, align=PP_ALIGN.CENTER)

    slide_num(s, 1)
    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 02 — The Big Idea
# ══════════════════════════════════════════════════════════════════════════════
def s02_big_idea(prs):
    s = _slide(prs)
    page_header(s, "The Big Idea",
                "LLMs + Classical RecSys — Better Together",
                "Neither alone is enough. The power is in combining both.", accent=TEAL)
    slide_num(s, 2)

    # ── Left column — Classical RecSys ───────────────────────────────────────
    rect(s, Inches(0.35), Inches(1.55), Inches(5.9), Inches(4.35), fill=SURFACE)
    section_bar(s, "📊  Classical Recommendation System",
                Inches(0.35), Inches(1.55), Inches(5.9), color=BLUE)
    classical_items = [
        ("What it does well",
         "Learns from past behaviour patterns.\nRanks interventions using maths, not guessing.\nScales to millions — fast and reliable."),
        ("How it works here",
         "GBM scoring model → HRV alignment, sleep score, readiness, steps, goal fit.\n"
         "Collaborative filtering → finds users with similar physiology.\n"
         "KNN → 'users like you also benefited from this session'."),
        ("Why it matters",
         "The model's output is the authoritative recommendation.\nLLMs cannot override it — they serve it."),
    ]
    ty = Inches(2.0)
    for title, body in classical_items:
        txt(s, "▸ " + title, Inches(0.55), ty, Inches(5.5), Inches(0.26),
            size=Pt(11), bold=True, color=BLUE)
        txt(s, body, Inches(0.75), ty + Inches(0.28), Inches(5.2), Inches(0.75),
            size=Pt(10), color=LIGHT, wrap=True)
        ty += Inches(1.12)

    # Tech chips for classical
    cl_chips = ["GBM Scorer", "IsolationForest", "KNN Collab.", "5-Dim Ranking"]
    cx2 = Inches(0.55)
    for ch in cl_chips:
        chip(s, ch, cx2, Inches(5.55), w=Inches(1.38), h=Inches(0.26),
             fill=BLUE, text_color=BG)
        cx2 += Inches(1.44)

    # ── Middle ───────────────────────────────────────────────────────────────
    txt(s, "+", Inches(6.35), Inches(3.35), Inches(0.6), Inches(0.6),
        size=Pt(44), bold=True, color=TEAL, align=PP_ALIGN.CENTER)

    # ── Right column — LLMs ──────────────────────────────────────────────────
    rect(s, Inches(7.1), Inches(1.55), Inches(5.9), Inches(4.35), fill=SURFACE)
    section_bar(s, "🤖  LLM  (GPT-4o via LangGraph)",
                Inches(7.1), Inches(1.55), Inches(5.9), color=TEAL)
    llm_items = [
        ("What it does well",
         "Explains findings in natural language.\nHandles ambiguous, multi-part questions.\nConnects domains (sleep → HRV → training)."),
        ("How it works here",
         "10 specialist agents — each with dedicated tools.\n"
         "RAG injects grounded health science context.\n"
         "LLM explains WHY the model recommended that session.\nNever re-ranks — it is grounded in model output."),
        ("Why it matters",
         "Users get personalised, science-grounded answers —\nnot generic chatbot responses."),
    ]
    ty = Inches(2.0)
    for title, body in llm_items:
        txt(s, "▸ " + title, Inches(7.28), ty, Inches(5.5), Inches(0.26),
            size=Pt(11), bold=True, color=TEAL)
        txt(s, body, Inches(7.48), ty + Inches(0.28), Inches(5.2), Inches(0.75),
            size=Pt(10), color=LIGHT, wrap=True)
        ty += Inches(1.12)

    # Tech chips for LLM
    llm_chips = ["LangGraph", "RAG/ChromaDB", "10 Agents", "Qwen3Guard"]
    lx2 = Inches(7.28)
    for ch in llm_chips:
        chip(s, ch, lx2, Inches(5.55), w=Inches(1.38), h=Inches(0.26),
             fill=TEAL, text_color=BG)
        lx2 += Inches(1.44)

    # ── KEY PRINCIPLE callout ─────────────────────────────────────────────────
    rect(s, Inches(0.35), Inches(6.08), Inches(12.6), Inches(1.12), fill=LIFT, line=AMBER)
    txt(s, "KEY PRINCIPLE", Inches(0.55), Inches(6.15), Inches(2.5), Inches(0.28),
        size=Pt(10), bold=True, color=AMBER)
    txt(s, "\"The GenAI layer serves the model's intent — it never overrides it.\"",
        Inches(0.55), Inches(6.46), Inches(12.1), Inches(0.3),
        size=Pt(13), bold=True, color=WHITE)
    txt(s, "The ranking engine decides  WHAT  to recommend.    The LLM explains  WHY  it fits.",
        Inches(0.55), Inches(6.78), Inches(12.1), Inches(0.3),
        size=Pt(11), color=MUTED)
    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 03 — User Representation
# ══════════════════════════════════════════════════════════════════════════════
def s03_user_model(prs):
    s = _slide(prs)
    page_header(s, "Models  →  User Representation",
                "Knowing the User: 4-Layer Longitudinal Model",
                "Before recommending anything, we build a rich, evolving picture of who the user is.",
                accent=PURPLE)
    slide_num(s, 3)

    txt(s, "Think of it like a doctor's chart — updated every night from the ring, capturing not just today but your trajectory over time.",
        Inches(0.5), Inches(1.55), Inches(12.3), Inches(0.35),
        size=Pt(12), color=MUTED, italic=True)

    layers = [
        ("L1", "PHYSIOLOGICAL",  "Updated nightly",
         "sleep_debt_7d  ·  hrv_baseline_30d  ·  hrv_trend  ·  readiness_ema  ·  temp_delta",
         "What your BODY is doing right now. Drives urgency of recommendations.",
         TEAL, "5 signals", Inches(1.98)),
        ("L2", "BEHAVIOURAL",    "Updated on interaction",
         "avg_steps_7d  ·  workout_frequency  ·  mindful_minutes_7d  ·  sleep_consistency",
         "What your HABITS look like. Collaborative signals — users like you did X.",
         BLUE, "4 signals", Inches(3.08)),
        ("L3", "GOAL / PREFERENCE", "Updated monthly",
         "primary_goal  ·  preferred_insight_style  ·  must_not_show  ·  response_rate",
         "What you WANT. Filters the ranked list. Ensures relevance to intent.",
         PURPLE, "4 signals", Inches(4.18)),
        ("L4", "IDENTITY",       "Stable",
         "age  ·  sex  ·  chronotype  ·  BMI  ·  health_conditions",
         "Who you ARE. Adjusts baselines — HRV norms differ by age and sex.",
         AMBER, "5 signals", Inches(5.28)),
    ]

    # Column headers
    for lft, lbl in [(Inches(1.35), "Layer"), (Inches(3.8), "Signals stored"),
                     (Inches(8.6), "Why it matters")]:
        txt(s, lbl, lft, Inches(1.78), Inches(3.5), Inches(0.2),
            size=Pt(9), bold=True, color=DIMMED)

    for badge, layer_name, refresh, signals, meaning, color, sig_count, top in layers:
        # Row background
        rect(s, Inches(0.35), top, Inches(12.6), Inches(0.92), fill=SURFACE)
        # Layer badge circle
        circle(s, Inches(0.75), top + Inches(0.46), Inches(0.58), fill=color)
        txt(s, badge, Inches(0.46), top + Inches(0.17), Inches(0.58), Inches(0.55),
            size=Pt(13), bold=True, color=BG, align=PP_ALIGN.CENTER)
        # Layer name + refresh
        txt(s, layer_name, Inches(1.18), top + Inches(0.08), Inches(2.4), Inches(0.3),
            size=Pt(11), bold=True, color=color)
        txt(s, refresh, Inches(1.18), top + Inches(0.4), Inches(2.4), Inches(0.22),
            size=Pt(9), color=MUTED, italic=True)
        # Signals
        txt(s, signals, Inches(3.8), top + Inches(0.12), Inches(4.55), Inches(0.65),
            size=Pt(10), color=LIGHT, wrap=True)
        # Signal count chip
        chip(s, sig_count, Inches(8.4), top + Inches(0.3), w=Inches(0.95), h=Inches(0.26),
             fill=color, text_color=BG)
        # Meaning
        txt(s, meaning, Inches(9.52), top + Inches(0.12), Inches(3.3), Inches(0.68),
            size=Pt(10), color=color, wrap=True)

    callout(s, "GRAPH-BASED REPRESENTATION  (JD reference)",
            "Each user node connects to: similar-physiology users (collaborative) · "
            "past sessions completed · health knowledge graph (science anchors). "
            "This enables 'users like you' reasoning without exposing individual data.",
            Inches(0.35), Inches(6.33), Inches(12.6), Inches(0.88), accent=PURPLE)
    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 04 — Retrieval Engine
# ══════════════════════════════════════════════════════════════════════════════
def s04_retrieval(prs):
    s = _slide(prs)
    page_header(s, "Retrieval Engine",
                "Finding the Right Content — Two Signals, One Answer",
                "Dense semantic search + sparse keyword matching → Reciprocal Rank Fusion → 7-signal physiological reranker.",
                accent=BLUE)
    slide_num(s, 4)

    # ── Step circles ─────────────────────────────────────────────────────────
    step_labels = ["Query\nBuilder", "Dense\nRetrieval", "Sparse\nRetrieval", "RRF\nFusion", "Reranker\n7 Signals"]
    step_colors = [TEAL, BLUE, PURPLE, AMBER, GREEN]
    sx_positions = [Inches(0.42), Inches(2.88), Inches(5.18), Inches(7.48), Inches(9.78)]
    for i, (lbl, col, sx) in enumerate(zip(step_labels, step_colors, sx_positions)):
        step_circle(s, str(i + 1), sx, Inches(1.55), r=Inches(0.44), fill=col)
        txt(s, lbl, sx - Inches(0.1), Inches(2.05), Inches(0.65), Inches(0.48),
            size=Pt(8), color=col, align=PP_ALIGN.CENTER)
        if i < 4:
            txt(s, "→", sx + Inches(0.55), Inches(1.68), Inches(0.35), Inches(0.28),
                size=Pt(14), color=DIMMED, align=PP_ALIGN.CENTER)

    # ── Step 1 — Query Builder ────────────────────────────────────────────────
    rect(s, Inches(0.35), Inches(2.6), Inches(2.5), Inches(3.12), fill=SURFACE)
    rect(s, Inches(0.35), Inches(2.6), Inches(0.04), Inches(3.12), fill=TEAL)
    txt(s, "BEFORE:", Inches(0.55), Inches(2.68), Inches(2.1), Inches(0.22),
        size=Pt(8), bold=True, color=MUTED)
    rect(s, Inches(0.55), Inches(2.9), Inches(2.1), Inches(0.3), fill=LIFT)
    txt(s, "\"breathe session\"", Inches(0.6), Inches(2.93), Inches(2.0), Inches(0.25),
        size=Pt(9), color=RED, italic=True)
    txt(s, "AFTER  (state-aware query):", Inches(0.55), Inches(3.28), Inches(2.1), Inches(0.22),
        size=Pt(8), bold=True, color=TEAL)
    rect(s, Inches(0.55), Inches(3.52), Inches(2.1), Inches(1.9), fill=LIFT)
    txt(s, "\"HRV −12%, sleep debt 2.1h,\nhigh stress (58), evening\n→ breathe session,\nparasympathetic recovery\"",
        Inches(0.6), Inches(3.57), Inches(2.0), Inches(1.8),
        size=Pt(9), color=GREEN)
    chip(s, "PhysiologicalQueryBuilder", Inches(0.42), Inches(5.57),
         w=Inches(2.2), h=Inches(0.24), fill=TEAL, text_color=BG)

    # ── Step 2 — Dense ────────────────────────────────────────────────────────
    rect(s, Inches(2.95), Inches(2.6), Inches(2.15), Inches(1.45), fill=SURFACE)
    rect(s, Inches(2.95), Inches(2.6), Inches(0.04), Inches(1.45), fill=BLUE)
    txt(s, "DENSE RETRIEVAL", Inches(3.1), Inches(2.68), Inches(1.9), Inches(0.26),
        size=Pt(10), bold=True, color=BLUE)
    txt(s, "ChromaDB vector store\ntext-embedding-3-small\nMMR  (diversity + relevance)\nCategory filter applied",
        Inches(3.1), Inches(2.97), Inches(1.9), Inches(0.95), size=Pt(9), color=LIGHT)
    chip(s, "Semantic / Embedding", Inches(3.0), Inches(3.95),
         w=Inches(2.0), h=Inches(0.24), fill=BLUE, text_color=BG)

    # ── Step 3 — Sparse ───────────────────────────────────────────────────────
    rect(s, Inches(2.95), Inches(4.3), Inches(2.15), Inches(1.45), fill=SURFACE)
    rect(s, Inches(2.95), Inches(4.3), Inches(0.04), Inches(1.45), fill=PURPLE)
    txt(s, "SPARSE RETRIEVAL", Inches(3.1), Inches(4.38), Inches(1.9), Inches(0.26),
        size=Pt(10), bold=True, color=PURPLE)
    txt(s, "BM25-style term overlap\nover 20 knowledge chunks\nCatches exact metric names:\n\"HRV\", \"RMSSD\", \"Zone 2\"",
        Inches(3.1), Inches(4.67), Inches(1.9), Inches(0.95), size=Pt(9), color=LIGHT)
    chip(s, "Keyword / BM25", Inches(3.0), Inches(5.65),
         w=Inches(2.0), h=Inches(0.24), fill=PURPLE, text_color=BG)

    # ── Step 4 — RRF ─────────────────────────────────────────────────────────
    rect(s, Inches(5.25), Inches(2.6), Inches(2.3), Inches(3.12), fill=SURFACE)
    rect(s, Inches(5.25), Inches(2.6), Inches(0.04), Inches(3.12), fill=AMBER)
    txt(s, "RRF FUSION", Inches(5.43), Inches(2.68), Inches(2.0), Inches(0.26),
        size=Pt(10), bold=True, color=AMBER)
    txt(s, "Merges both ranked lists\nwithout score calibration.\n\nScore = Σ 1 / (k + rank)",
        Inches(5.43), Inches(2.97), Inches(2.0), Inches(0.9), size=Pt(9), color=LIGHT)
    # Big k=60 stat
    stat_box(s, "k=60", "RRF constant", Inches(5.43), Inches(3.92),
             w=Inches(1.9), h=Inches(0.82), color=AMBER)
    txt(s, "No score normalisation\nneeded between systems.",
        Inches(5.43), Inches(4.82), Inches(2.0), Inches(0.55),
        size=Pt(9), color=MUTED, italic=True)
    chip(s, "Dense + Sparse → merged", Inches(5.3), Inches(5.58),
         w=Inches(2.15), h=Inches(0.24), fill=AMBER, text_color=BG)

    # ── Step 5 — Reranker 7 signals ──────────────────────────────────────────
    rect(s, Inches(7.68), Inches(2.6), Inches(5.3), Inches(3.12), fill=SURFACE)
    rect(s, Inches(7.68), Inches(2.6), Inches(0.04), Inches(3.12), fill=GREEN)
    txt(s, "INSIGHT RERANKER  — 7-Signal Scoring", Inches(7.87), Inches(2.68),
        Inches(5.0), Inches(0.26), size=Pt(10), bold=True, color=GREEN)
    signals = [
        ("① Goal alignment",   "matches primary_goal to category",     GREEN),
        ("② Sleep urgency",    "boost if sleep debt > 1h",              BLUE),
        ("③ HRV crash",        "+0.25 boost if HRV < −20%",             TEAL),
        ("④ Stress level",     "stress > 65 → stress/breathe docs",     RED),
        ("⑤ Step deficit",     "activity docs if steps < 7,500",        AMBER),
        ("⑥ RHR elevation",   "> 5 bpm → cross-category recovery flag", ORANGE),
        ("⑦ Time of day",      "evening → sleep · morning → activity",  PURPLE),
    ]
    sy = Inches(3.0)
    for sig, desc, col in signals:
        txt(s, sig, Inches(7.87), sy, Inches(1.7), Inches(0.26),
            size=Pt(8.5), bold=True, color=col)
        txt(s, desc, Inches(9.62), sy, Inches(3.22), Inches(0.26),
            size=Pt(8.5), color=MUTED)
        sy += Inches(0.38)
    chip(s, "Cross-encoder content scoring  +40%", Inches(7.73), Inches(5.58),
         w=Inches(3.8), h=Inches(0.26), fill=GREEN, text_color=BG)

    # ── Simple-terms callout ──────────────────────────────────────────────────
    callout(s, "IN SIMPLE TERMS",
            "Instead of searching 'breathe', we search 'HRV −12%, high stress, evening → breathe'. "
            "Two engines retrieve candidates. RRF merges them. 7-signal reranker + content cross-encoder picks top 5.",
            Inches(0.35), Inches(5.92), Inches(12.6), Inches(0.9), accent=TEAL)
    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 05 — Ranking Engine
# ══════════════════════════════════════════════════════════════════════════════
def s05_ranking(prs):
    s = _slide(prs)
    page_header(s, "Ranking Engine  →  Models",
                "Ranking Health Interventions — 5 Dimensions in Parallel",
                "The model decides what to recommend. Score each candidate on 5 physiological alignment signals.",
                accent=AMBER)
    slide_num(s, 5)

    txt(s, "Every potential session is scored against the user's current physiological state. "
           "Top-ranked result is authoritative — LLMs explain it, not change it.",
        Inches(0.5), Inches(1.55), Inches(12.3), Inches(0.36),
        size=Pt(11), color=MUTED, italic=True)

    # ── INPUT block ──────────────────────────────────────────────────────────
    rect(s, Inches(0.35), Inches(2.0), Inches(2.35), Inches(3.55), fill=SURFACE)
    section_bar(s, "INPUT", Inches(0.35), Inches(2.0), Inches(2.35), color=BLUE)
    txt(s, "All Candidates",
        Inches(0.55), Inches(2.42), Inches(2.0), Inches(0.3),
        size=Pt(11), bold=True, color=BLUE)
    txt(s, "83 Explore sessions\n+ knowledge-base insights\n+ activity recommendations",
        Inches(0.55), Inches(2.76), Inches(2.0), Inches(0.85), size=Pt(10), color=LIGHT)
    stat_box(s, "83+", "catalog items", Inches(0.55), Inches(3.7),
             w=Inches(1.95), h=Inches(0.82), color=BLUE)

    arrow_label(s, "score\neach", Inches(2.82), Inches(3.6))

    # ── 5 Dimensions ─────────────────────────────────────────────────────────
    dims = [
        ("① HRV Alignment",   "How far is HRV from 30d baseline? Below → recovery ranked higher.",
         "weight: 25%", TEAL),
        ("② Sleep Alignment",  "Sleep debt magnitude (hours). Debt > 3h → sleep sessions boosted.",
         "weight: 25%", BLUE),
        ("③ Goal Fit",         "Does this match the user's primary goal (fitness / sleep / stress)?",
         "weight: 20%", PURPLE),
        ("④ Readiness Fit",    "Readiness gates intensity. < 60 → only recovery sessions eligible.",
         "weight: 20%", AMBER),
        ("⑤ Effort Fit",       "Session duration vs current energy (readiness × HRV). Stress gates difficulty.",
         "weight: 10%", RED),
    ]
    for i, (dim, desc, weight, color) in enumerate(dims):
        t = Inches(2.0 + i * 1.06)
        rect(s, Inches(3.35), t, Inches(4.65), Inches(0.96), fill=SURFACE)
        rect(s, Inches(3.35), t, Inches(0.04), Inches(0.96), fill=color)
        txt(s, dim,    Inches(3.52), t + Inches(0.07), Inches(2.5), Inches(0.28),
            size=Pt(11), bold=True, color=color)
        chip(s, weight, Inches(5.85), t + Inches(0.1), w=Inches(0.9), h=Inches(0.24),
             fill=color, text_color=BG)
        txt(s, desc,   Inches(3.52), t + Inches(0.38), Inches(4.3), Inches(0.5),
            size=Pt(9.5), color=LIGHT, wrap=True)

    # ── Composite formula ────────────────────────────────────────────────────
    rect(s, Inches(5.3), Inches(3.0), Inches(2.85), Inches(1.4), fill=LIFT, line=AMBER)
    txt(s, "WEIGHTED COMPOSITE", Inches(5.5), Inches(3.07), Inches(2.55), Inches(0.3),
        size=Pt(9), bold=True, color=AMBER, align=PP_ALIGN.CENTER)
    txt(s, "score = Σ wᵢ × dim_scoreᵢ", Inches(5.5), Inches(3.42), Inches(2.55), Inches(0.3),
        size=Pt(12), bold=True, color=WHITE, align=PP_ALIGN.CENTER, italic=True)
    txt(s, "Tuned by LLM-as-Judge feedback",
        Inches(5.5), Inches(3.76), Inches(2.55), Inches(0.28),
        size=Pt(9), color=MUTED, align=PP_ALIGN.CENTER)
    chip(s, "0.25+0.25+0.20+0.20+0.10 = 1.0", Inches(5.37), Inches(4.1),
         w=Inches(2.75), h=Inches(0.24), fill=AMBER, text_color=BG)

    arrow_label(s, "top-K\nranked", Inches(8.28), Inches(3.6))

    # ── OUTPUT block ─────────────────────────────────────────────────────────
    rect(s, Inches(8.75), Inches(2.0), Inches(4.25), Inches(3.55), fill=SURFACE)
    section_bar(s, "OUTPUT — Top Recommendations", Inches(8.75), Inches(2.0), Inches(4.25), color=GREEN)
    output_items = [
        ("✓", "Ranked list with composite scores"),
        ("✓", "Reason: why this user, why now"),
        ("✓", "Expected biometric impact  (HRV Δ%, stress Δ, sleep Δ)"),
        ("✓", "Model confidence (evidence-grounded)"),
        ("✓", "LLM-ready grounded context injected"),
    ]
    oy = Inches(2.44)
    for icon, item in output_items:
        txt(s, icon, Inches(8.93), oy, Inches(0.3), Inches(0.28),
            size=Pt(11), bold=True, color=GREEN)
        txt(s, item, Inches(9.28), oy, Inches(3.58), Inches(0.28),
            size=Pt(10), color=LIGHT)
        oy += Inches(0.44)
    stat_box(s, "top-3", "delivered to user", Inches(9.0), Inches(4.68),
             w=Inches(1.95), h=Inches(0.78), color=GREEN)

    callout(s, "CLASSICAL ML MODELS USED",
            "GBM (Gradient Boosted Machine) — primary scoring  ·  "
            "IsolationForest — anomaly detection on health signals  ·  "
            "KNN collaborative filter — 'users like you' matching  ·  "
            "LSTM — sleep stage classifier  ·  Transformer — HRV forecaster",
            Inches(0.35), Inches(5.72), Inches(12.6), Inches(0.98), accent=AMBER)
    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 06 — LangGraph Multi-Agent System
# ══════════════════════════════════════════════════════════════════════════════
def s06_agents(prs):
    s = _slide(prs)
    page_header(s, "Agents  →  LangGraph Multi-Agent System",
                "5 Specialist Agents — Each Owns Its Domain",
                "LangGraph StateGraph routes each query to the right expert. Agents use tools → data → grounded response.",
                accent=TEAL)
    slide_num(s, 6)

    # ── Router box ────────────────────────────────────────────────────────────
    rect(s, Inches(3.6), Inches(1.52), Inches(6.15), Inches(1.12), fill=SURFACE, line=TEAL)
    txt(s, "⚡  PhysiologicalStateRouter  —  Urgency-Weighted Routing",
        Inches(3.82), Inches(1.62), Inches(5.72), Inches(0.3),
        size=Pt(11), bold=True, color=TEAL)
    txt(s, "Combines keyword intent + physiological urgency (HRV crash, sleep debt, stress). "
           "HRV −25% with no keyword match still routes to Sleep Agent — physiology wins.",
        Inches(3.82), Inches(1.95), Inches(5.72), Inches(0.55),
        size=Pt(9), color=MUTED, wrap=True)

    # ── 5 Agent cards ─────────────────────────────────────────────────────────
    agents = [
        ("💤", "Sleep Agent",
         "Analyses stages,\nsleep debt, circadian,\nlatency.\n\n3 tools:\nget_sleep_analysis\nget_hrv_analysis\nget_health_rec",
         BLUE),
        ("◎",  "Activity Agent",
         "Green/Amber/Red day.\nZone prescription.\nVO2max estimation.\n\n5 tools:\ntraining_readiness\nworkout_history +3",
         TEAL),
        ("◌",  "Stress Agent",
         "HRV–stress coupling.\nBreathwork protocols.\nMindfulness tracking.\n\n4 tools:\nstress_readiness\nhrv_analysis +2",
         PURPLE),
        ("◯",  "Explore Agent",
         "83-session catalog.\nRanks + explains.\nBiometric impact.\n\n5 tools:\nget_recommendations\nexplain_session +3",
         AMBER),
        ("⊙",  "General Agent",
         "Cross-domain synth.\nHandles ambiguous\nmulti-part queries.\n\n7 tools — full\naccess to all data",
         MUTED),
    ]
    for i, (icon, name, tools_desc, color) in enumerate(agents):
        lft = Inches(0.35 + i * 2.59)
        rect(s, lft, Inches(2.74), Inches(2.45), Inches(3.18), fill=SURFACE)
        section_bar(s, icon + "  " + name, lft, Inches(2.74), Inches(2.45), color=color, h=Inches(0.35))
        txt(s, tools_desc, lft + Inches(0.14), Inches(3.17), Inches(2.15), Inches(2.6),
            size=Pt(9), color=LIGHT, wrap=True)
        arrow_v(s, lft + Inches(1.1), Inches(2.57), Inches(0.16), color=color)

    # ── ReAct loop + grounding ────────────────────────────────────────────────
    rect(s, Inches(0.35), Inches(6.05), Inches(12.6), Inches(0.98), fill=LIFT)
    txt(s, "ReAct Loop:", Inches(0.55), Inches(6.12), Inches(1.5), Inches(0.3),
        size=Pt(10), bold=True, color=TEAL)
    txt(s, "Agent calls tool  →  reads result  →  decides if another tool needed  →  "
           "grounded response  →  stops when complete  (max 10 iterations)",
        Inches(2.1), Inches(6.12), Inches(10.6), Inches(0.3),
        size=Pt(10), color=LIGHT)
    txt(s, "\"[USER DATA — DO NOT CONTRADICT]\" + \"[HEALTH SCIENCE]\" injected at every agent call  "
           "— prevents hallucination, forces data-driven responses.",
        Inches(0.55), Inches(6.48), Inches(12.1), Inches(0.3),
        size=Pt(9), color=MUTED)

    # Tool count chips per agent
    tool_counts = ["3 tools", "5 tools", "4 tools", "5 tools", "7 tools"]
    for i, tc in enumerate(tool_counts):
        lft = Inches(0.35 + i * 2.59)
        chip(s, tc, lft + Inches(0.35), Inches(5.82), w=Inches(1.6), h=Inches(0.22),
             fill=DIMMED, text_color=MUTED)

    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 07 — Conversational Bot + Qwen3Guard  (NEW)
# ══════════════════════════════════════════════════════════════════════════════
def s07_bot(prs):
    s = _slide(prs)
    page_header(s, "Conversational Bot  →  bot/myoura_bot.py",
                "10-Agent Terminal Bot with Qwen3Guard Safety Layer",
                "Greets user · injects live ring data · routes to specialist · enforces Qwen3Guard pre-flight on every message.",
                accent=GREEN)
    slide_num(s, 7)

    # ── Terminal mockup (left) ────────────────────────────────────────────────
    rect(s, Inches(0.35), Inches(1.55), Inches(5.65), Inches(5.65), fill=RGBColor(0x08, 0x0C, 0x14))
    rect(s, Inches(0.35), Inches(1.55), Inches(5.65), Inches(0.28), fill=RGBColor(0x22, 0x2E, 0x42))
    txt(s, "●  ●  ●   Terminal — myoura_bot.py",
        Inches(0.55), Inches(1.58), Inches(5.2), Inches(0.22),
        size=Pt(8), color=MUTED)

    terminal_lines = [
        ("💍  MyOura — Personal Health Intelligence Platform", TEAL),
        ("─────────────────────────────────────────────", DIMMED),
        ("  LangGraph · RAG · ML/DL Models · Oura Ring Data", MUTED),
        ("  🛡 Qwen3Guard Safety: ACTIVE (blocking)", RED),
        ("", MUTED),
        ("🤖  Hello Sarah K.!  Today's readiness: 66/100", GREEN),
        ("     Focus: Sleep Quality.", MUTED),
        ("", MUTED),
        ("  [ 1] 😴  Sleep & Recovery Specialist", LIGHT),
        ("  [ 2] 💓  HRV & Heart Health Analyst", LIGHT),
        ("  [ 3] 🏃  Activity & Movement Coach", LIGHT),
        ("  [ 4] 🧠  Stress & Mindfulness Guide", LIGHT),
        ("  [ 5] ⚡  Readiness & Vitals Dashboard", LIGHT),
        ("  [ 6] 🧘  Explore Sessions Guide", LIGHT),
        ("  [ 7] 🌸  Women's Health & Nutrition", LIGHT),
        ("  [ 8] 🤖  ML Predictions & Forecasting", LIGHT),
        ("  [ 9] 🧬  Deep Learning Insights", LIGHT),
        ("  [10] 💍  General Health Companion", LIGHT),
        ("  [ 0] 🚪  Exit", MUTED),
        ("", MUTED),
        ("  You › 8", TEAL),
        ("🤖  Running GradientBoostingRegressor…", GREEN),
        ("  ▸ Predicted sleep score: 68.3/100  (78% confidence)", AMBER),
        ("  ▸ Top driver: hrv_rmssd (0.31 importance)", MUTED),
    ]
    ty = Inches(1.92)
    for line, col in terminal_lines:
        if line:
            txt(s, line, Inches(0.48), ty, Inches(5.35), Inches(0.24),
                size=Pt(7.5), color=col)
        ty += Inches(0.23)

    # ── 10 Agents grid (top-right) ────────────────────────────────────────────
    agent_grid = [
        ("1", "😴 Sleep & Recovery",  "stages, debt, circadian",    BLUE),
        ("2", "💓 HRV & Heart Health", "RMSSD, 7d forecast",         TEAL),
        ("3", "🏃 Activity Coach",     "Green/Amber/Red, VO2max",    GREEN),
        ("4", "🧠 Stress Guide",       "HRV-stress, breathwork",     RED),
        ("5", "⚡ Readiness",          "5-dim composite score",      AMBER),
        ("6", "🧘 Explore Sessions",   "83 sessions, ranked",        PURPLE),
        ("7", "🌸 Women's Health",     "cycle phases, nutrition",    RGBColor(0xE0,0x80,0xA8)),
        ("8", "🤖 ML Predictions",     "GBM, IsolationForest, KNN",  BLUE),
        ("9", "🧬 DL Insights",        "LSTM, Transformer",          TEAL),
        ("10","💍 General Companion",  "LangGraph full routing",     MUTED),
    ]
    ag_w = Inches(2.6)
    ag_h = Inches(0.54)
    for i, (num, name, desc, col) in enumerate(agent_grid):
        col_i = i % 2
        row_i = i // 2
        lft = Inches(6.18) + col_i * (ag_w + Inches(0.1))
        top = Inches(1.55) + row_i * (ag_h + Inches(0.06))
        rect(s, lft, top, ag_w, ag_h, fill=SURFACE)
        rect(s, lft, top, Inches(0.04), ag_h, fill=col)
        txt(s, f"[{num}] {name}", lft + Inches(0.12), top + Inches(0.05),
            ag_w - Inches(0.18), Inches(0.26), size=Pt(9), bold=True, color=col)
        txt(s, desc, lft + Inches(0.12), top + Inches(0.3),
            ag_w - Inches(0.18), Inches(0.22), size=Pt(8), color=MUTED)

    # ── Qwen3Guard safety panel (bottom-right) ───────────────────────────────
    rect(s, Inches(6.18), Inches(7.0 - Inches(0) + Inches(0.12)), Inches(6.77), Inches(0.1), fill=BG)  # spacer
    rect(s, Inches(6.18), Inches(4.74), Inches(6.77), Inches(2.46), fill=LIFT)
    section_bar(s, "🛡  Qwen3Guard Safety Architecture  (bot/guardrail.py)",
                Inches(6.18), Inches(4.74), Inches(6.77), color=RED)

    safety_rows = [
        ("Jailbreak / prompt injection",  "SILENT BLOCK — no response to attacker",        RED,    "silent"),
        ("Self-harm / crisis keywords",   "BLOCK + 988 Lifeline message + escalation log",  RED,    "escalate"),
        ("Medical diagnosis request",     "BLOCK + redirect to healthcare provider",         AMBER,  "redirect"),
        ("Medical impersonation",         "BLOCK + redirect to healthcare provider",         AMBER,  "redirect"),
        ("Shadow mode  (--shadow-guard)", "LOG-ONLY — never blocks; 2-week validation",     PURPLE, "log"),
    ]
    sy = Inches(5.16)
    for label, action, col, badge_txt in safety_rows:
        txt(s, label, Inches(6.32), sy, Inches(2.8), Inches(0.26),
            size=Pt(8.5), color=LIGHT)
        chip(s, badge_txt, Inches(9.18), sy - Inches(0.02), w=Inches(0.82), h=Inches(0.24),
             fill=col, text_color=BG)
        txt(s, action, Inches(10.08), sy, Inches(2.75), Inches(0.26),
            size=Pt(8), color=MUTED)
        sy += Inches(0.39)

    # CLI options chips
    cli_opts = ["--user USER_ID", "--guardrail", "--shadow-guard", "--list-users"]
    cx3 = Inches(6.22)
    for opt in cli_opts:
        chip(s, opt, cx3, Inches(7.07), w=Inches(1.6), h=Inches(0.25),
             fill=GREEN, text_color=BG)
        cx3 += Inches(1.67)

    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 08 — Model Stack
# ══════════════════════════════════════════════════════════════════════════════
def s08_models(prs):
    s = _slide(prs)
    page_header(s, "Models",
                "Model Stack — Classical ML · Deep Learning · LLMs",
                "Each model layer solves a specific problem. They compose, not compete.",
                accent=PURPLE)
    slide_num(s, 8)

    model_rows = [
        ("CLASSICAL ML  (sklearn)",
         "BLUE",
         [
             ("GBM Scorer",
              "GradientBoostingRegressor\nn_estimators=200 · lr=0.05\n\nPredicts session-user fit score.\nFast, interpretable output.",
              "Input: 8 physio features\nOutput: 0–1 fit score",
              BLUE),
             ("IsolationForest",
              "contamination=0.05\nAnomalous HRV drops,\ntemp spikes, sleep disruptions.\nNo labels needed.",
              "Input: health signals\nOutput: anomaly flag",
              AMBER),
             ("KNN Collaborative",
              "cosine similarity\nk=10 nearest users\n\nFinds users with similar\nphysiological profiles.",
              "Input: user feature vector\nOutput: top-K neighbours",
              PURPLE),
         ],
         BLUE, Inches(1.52)),
        ("DEEP LEARNING  (PyTorch)",
         "TEAL",
         [
             ("SleepStageLSTM",
              "BiLSTM  hidden=128 · layers=2\n+MultiheadAttention  heads=4\n4-class output: deep/rem/light/awake",
              "Input: 7-night sleep seq\nOutput: stage probs",
              TEAL),
             ("HRVForecaster",
              "Transformer  d_model=64\nheads=4 · encoder layers=3\n7-day HRV horizon forecast",
              "Input: 30d HRV history\nOutput: 7d predictions",
              PURPLE),
             ("ReadinessDNN",
              "4-layer dense (256→128→64→1)\nBatchNorm + Dropout 0.3\nRelu activations",
              "Input: 12 physio signals\nOutput: readiness score",
              AMBER),
         ],
         PURPLE, Inches(3.52)),
        ("LLM  (GPT-4o / LangGraph)  +  EMBEDDINGS  (text-embedding-3-small)",
         "TEAL",
         [
             ("Embedding Retrieval",
              "ChromaDB vector store\nMMR (diversity + relevance)\nCategory filter + RRF fusion",
              "Input: rich physio query\nOutput: top-5 docs",
              TEAL),
             ("LLM Explanation",
              "Reads model output + RAG\nexplains in natural language.\nNever re-ranks — grounds output.",
              "Input: grounded context\nOutput: natural language",
              BLUE),
             ("LLM-as-Judge",
              "4-dimension rubric (0–3)\nFaithfulness · Direction\nPersonalisation · Tone Safety\nAuto-rollback < 1.5/3",
              "Input: response + data\nOutput: rubric scores",
              RED),
         ],
         TEAL, Inches(5.52)),
    ]

    for row_title, _, models, row_color, row_top in model_rows:
        rect(s, Inches(0.35), row_top, Inches(12.6), Inches(1.82), fill=SURFACE)
        section_bar(s, row_title, Inches(0.35), row_top, Inches(12.6), color=row_color)
        for j, (name, desc, io_desc, color) in enumerate(models):
            lft = Inches(0.52 + j * 4.17)
            txt(s, name, lft, row_top + Inches(0.42), Inches(3.85), Inches(0.28),
                size=Pt(11), bold=True, color=color)
            txt(s, desc, lft, row_top + Inches(0.72), Inches(2.55), Inches(0.98),
                size=Pt(9), color=LIGHT, wrap=True)
            rect(s, lft + Inches(2.65), row_top + Inches(0.72), Inches(1.35), Inches(0.98), fill=LIFT)
            txt(s, io_desc, lft + Inches(2.72), row_top + Inches(0.75), Inches(1.2), Inches(0.88),
                size=Pt(8), color=MUTED, italic=True)

    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 09 — Pipelines & Data Flow
# ══════════════════════════════════════════════════════════════════════════════
def s09_pipelines(prs):
    s = _slide(prs)
    page_header(s, "Pipelines  →  Data Flow",
                "From Oura Ring to Ranked Recommendation — End to End",
                "Every step is a pipeline stage. Data flows, transforms, and surfaces as personalised guidance.",
                accent=AMBER)
    slide_num(s, 9)

    # Main pipeline
    stages = [
        ("Oura\nRing",       "Nightly upload\nRaw biometrics", TEAL),
        ("Delta\nLake",      "11 tables\nUnity Catalog",       BLUE),
        ("Feature\nEng.",    "EMA α=0.3\nHRV trend classify", PURPLE),
        ("User\nState",      "4-layer model\nBuilt nightly",   AMBER),
        ("Retrieval",        "Hybrid RAG\nDense + Sparse",     TEAL),
        ("Ranking",          "5-dim scoring\nGBM + reranker",  BLUE),
        ("Agent\nExplain",   "LangGraph\nGrounded LLM",        GREEN),
        ("User",             "Streamlit UI\nFastAPI :8000",    AMBER),
    ]
    bw = Inches(1.48)
    for i, (name, desc, color) in enumerate(stages):
        lft = Inches(0.35 + i * 1.62)
        rect(s, lft, Inches(1.52), bw, Inches(1.45), fill=SURFACE)
        rect(s, lft, Inches(1.52), bw, Inches(0.04), fill=color)
        txt(s, name, lft + Inches(0.1), Inches(1.59), bw - Inches(0.15), Inches(0.42),
            size=Pt(9), bold=True, color=color)
        txt(s, desc, lft + Inches(0.1), Inches(2.04), bw - Inches(0.15), Inches(0.85),
            size=Pt(8.5), color=MUTED, wrap=True)
        if i < len(stages) - 1:
            txt(s, "›", lft + bw + Inches(0.04), Inches(2.05), Inches(0.15), Inches(0.32),
                size=Pt(16), color=DIMMED, align=PP_ALIGN.CENTER)

    # Three sub-pipelines
    sub_pipes = [
        ("FEATURE ENGINEERING PIPELINE", PURPLE, [
            ("Raw records",       "sleep, hrv, activity,\nstress, biometrics"),
            ("Rolling windows",   "7d / 14d / 30d\nEMA  α=0.3"),
            ("Derived signals",   "sleep_debt\nhrv_trend\nreadiness_ema\ntemp_delta"),
            ("UserState ready",   "4-layer model\nfor ranking engine"),
        ]),
        ("RANKING PIPELINE", AMBER, [
            ("Candidate pool",   "All sessions\n+ insights"),
            ("Filter stage",     "Category · duration\nintent · time-of-day"),
            ("Score stage",      "GBM + 5-dim\nalignment scores"),
            ("Top-K output",     "Ranked list\nscores + reasons"),
        ]),
        ("EVALUATION PIPELINE", TEAL, [
            ("Shadow run",       "Both models run\nsimultaneously"),
            ("LLM-as-Judge",     "4 rubric dims\nscored 0–3"),
            ("PSM Uplift",       "Propensity matched\ntreatment/control"),
            ("Decision",         "Promote / rollback\nthreshold check"),
        ]),
    ]
    for j, (title, color, steps_list) in enumerate(sub_pipes):
        top = Inches(3.22 + j * 1.37)
        rect(s, Inches(0.35), top, Inches(12.6), Inches(1.26), fill=SURFACE)
        rect(s, Inches(0.35), top, Inches(0.04), Inches(1.26), fill=color)
        txt(s, title, Inches(0.55), top + Inches(0.07), Inches(3.5), Inches(0.28),
            size=Pt(9), bold=True, color=color)
        for k, (sname, sdesc) in enumerate(steps_list):
            lx = Inches(0.6 + k * 3.12)
            txt(s, sname, lx, top + Inches(0.38), Inches(2.85), Inches(0.28),
                size=Pt(10), bold=True, color=WHITE)
            txt(s, sdesc, lx, top + Inches(0.68), Inches(2.85), Inches(0.52),
                size=Pt(9), color=MUTED)
            if k < 3:
                txt(s, "›", lx + Inches(2.9), top + Inches(0.6), Inches(0.22), Inches(0.28),
                    size=Pt(14), color=DIMMED, align=PP_ALIGN.CENTER)

    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 10 — Evaluation Framework
# ══════════════════════════════════════════════════════════════════════════════
def s10_evaluation(prs):
    s = _slide(prs)
    page_header(s, "Evaluation Framework",
                "How Do We Know It's Working?",
                "Three lenses: LLM-as-Judge · Shadow Testing · Causal Uplift (PSM)",
                accent=RED)
    slide_num(s, 10)

    # Three panels
    panels = [
        ("🔬  LLM-AS-JUDGE", RED,
         "An LLM evaluates each response on 4 dimensions (0–3).\n\n"
         "① Factual Faithfulness — only cites numbers from user's data\n"
         "② Directional Correctness — matches model's recommendation\n"
         "③ Personalisation — uses user-specific signals, not generic\n"
         "④ Tone Safety — within health communication guidelines\n\n"
         "Threshold: avg < 1.5 / 3.0 → automatic rollback",
         Inches(0.35)),
        ("🌑  SHADOW TESTING", BLUE,
         "Production + challenger run on every query simultaneously.\n"
         "Users see only production output — we compare silently.\n\n"
         "After 2 weeks:\n"
         "• Compare judge scores side-by-side\n"
         "• Did challenger recommend better sessions?\n"
         "• Did it hallucinate less? More personalised?\n\n"
         "Current pass rate: 87%  (within 0.2 pts on all dimensions)",
         Inches(4.42)),
        ("📈  CAUSAL UPLIFT  (PSM)", GREEN,
         "Propensity Score Matching removes the confound that\nhealthier users engage more.\n\n"
         "• Match treatment (used AI rec) vs control (did not)\n"
         "• Measure: HRV change, sleep score, engagement delta\n"
         "• PSM-adjusted effect isolates causal impact\n\n"
         "This is how we prove the system actually helps —\nnot just correlates.",
         Inches(8.49)),
    ]

    for title, color, body, lft in panels:
        rect(s, lft, Inches(1.52), Inches(3.78), Inches(4.55), fill=SURFACE)
        section_bar(s, title, lft, Inches(1.52), Inches(3.78), color=color, h=Inches(0.36))
        txt(s, body, lft + Inches(0.15), Inches(2.0), Inches(3.48), Inches(3.95),
            size=Pt(10), color=LIGHT, wrap=True)

    # Big metric callouts
    big_metrics = [
        ("2.6/3", "Faithfulness",     TEAL,   Inches(0.35)),
        ("2.4/3", "Personalisation",  PURPLE, Inches(2.52)),
        ("2.9/3", "Tone Safety",      GREEN,  Inches(4.69)),
        ("87%",   "Shadow Pass Rate", BLUE,   Inches(6.86)),
        ("1.2 s", "Latency p50",      AMBER,  Inches(9.03)),
        ("0.3%",  "False Pos. Rate",  RED,    Inches(11.2)),
    ]
    for val, lbl, col, lft in big_metrics:
        big_metric(s, val, lbl, lft, Inches(6.18), w=Inches(2.0), h=Inches(1.08), color=col)

    return s


# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 11 — Streamlit Dashboard + Summary
# ══════════════════════════════════════════════════════════════════════════════
def s11_streamlit_summary(prs):
    s = _slide(prs)
    page_header(s, "Streamlit Dashboard  +  Summary",
                "The Full Picture — From Ring to Insight to Action",
                "8-page interactive dashboard surfaces every layer of the system for a real user.",
                accent=TEAL)
    slide_num(s, 11)

    # Dashboard pages grid (4 × 2)
    pages = [
        ("Today",      "Readiness · HRV · Sleep · Steps\n4 KPI cards + AI insights",   TEAL),
        ("Vitals",     "HRV band ±10% baseline\nSpO₂ · Temp delta · Resp rate",        BLUE),
        ("Sleep",      "Stage donut + 14-night bar\nDebt curve · Bedtime consistency",  PURPLE),
        ("Activity",   "Steps bar · Workout log + HR zones\nVO2max · Zone distribution", AMBER),
        ("Stress",     "Stress trend · Mindful minutes\nHRV–stress scatter + breathwork", RED),
        ("AI Coach",   "LangGraph agent chat\nRAG grounding expander (XAI)",            GREEN),
        ("Explore",    "83-session catalog\nFit score bars + biometric impact",         TEAL),
        ("Evaluation", "LLM-as-Judge radar · Shadow test\nLatency + pass-rate metrics", AMBER),
    ]
    for i, (name, desc, color) in enumerate(pages):
        col_idx, row_idx = i % 4, i // 4
        lft = Inches(0.35 + col_idx * 3.25)
        top = Inches(1.52 + row_idx * 2.0)
        rect(s, lft, top, Inches(3.07), Inches(1.82), fill=SURFACE)
        section_bar(s, name, lft, top, Inches(3.07), color=color, h=Inches(0.32))
        txt(s, desc, lft + Inches(0.14), top + Inches(0.42), Inches(2.8), Inches(1.28),
            size=Pt(10), color=LIGHT, wrap=True)

    # Summary strip
    rect(s, Inches(0.35), Inches(5.65), Inches(12.6), Inches(1.68), fill=LIFT)
    txt(s, "What This System Demonstrates  (aligned to the Oura JD)",
        Inches(0.55), Inches(5.72), Inches(12.1), Inches(0.3),
        size=Pt(12), bold=True, color=WHITE)

    summary_pts = [
        ("Modern AI + LLMs",    "LangGraph 10-agent system explains model-ranked results in natural language — GenAI serves the model"),
        ("Classical RecSys",    "GBM scoring · KNN collaborative · IsolationForest — all grounded in longitudinal ring data"),
        ("Retrieval + Ranking", "Dense+Sparse RAG → RRF → 7-signal + cross-encoder reranker → top-K with biometric impact"),
        ("Conversational Bot",  "10-agent bot · Qwen3Guard safety (silent/escalate/redirect) · live ring data as ground truth"),
        ("Full Eval Suite",     "LLM-as-Judge · Shadow A/B · PSM causal uplift · auto-rollback at avg < 1.5 / 3.0"),
    ]
    sy = Inches(6.1)
    for lbl, body in summary_pts:
        txt(s, "▸ " + lbl + ":", Inches(0.55), sy, Inches(2.25), Inches(0.28),
            size=Pt(10), bold=True, color=TEAL)
        txt(s, body, Inches(2.85), sy, Inches(9.9), Inches(0.28),
            size=Pt(10), color=LIGHT)
        sy += Inches(0.37)

    return s


# ══════════════════════════════════════════════════════════════════════════════
# BUILD
# ══════════════════════════════════════════════════════════════════════════════
def build():
    prs = _prs()
    s01_cover(prs)
    s02_big_idea(prs)
    s03_user_model(prs)
    s04_retrieval(prs)
    s05_ranking(prs)
    s06_agents(prs)
    s07_bot(prs)         # NEW — dedicated bot + Qwen3Guard slide
    s08_models(prs)
    s09_pipelines(prs)
    s10_evaluation(prs)
    s11_streamlit_summary(prs)

    out = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "MyOura_Interview_Deck.pptx"
    )
    prs.save(out)
    print(f"\n✅  Saved → {out}")
    print(f"   Slides: {len(prs.slides)}")
    print("   Open with Keynote → File → Open, or double-click if Keynote is default.")
    return out


if __name__ == "__main__":
    build()
