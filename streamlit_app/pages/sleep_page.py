"""
MyOura - Sleep Detail Page Component
"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np


def render_sleep_detail(df: pd.DataFrame, user_id: str):
    """Render the detailed sleep analytics page"""
    st.markdown("## 😴 Sleep Analytics")
    st.caption("Science-backed insights from your Oura Ring sleep data")

    if df.empty:
        st.warning("No sleep data available")
        return

    latest = df.iloc[-1]
    avg_7d = df.tail(7)

    # Top KPIs
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Sleep Score", f"{latest['sleep_score']:.0f}/100")
    col2.metric("Total Sleep", f"{latest.get('time_asleep_minutes', 436)/60:.1f}h")
    col3.metric("Deep Sleep", f"{latest.get('deep_minutes', 85):.0f}m", "target: 90m")
    col4.metric("REM Sleep", f"{latest.get('rem_minutes', 95):.0f}m", "target: 100m")
    col5.metric("7-Day Avg", f"{avg_7d['sleep_score'].mean():.0f}/100")

    # Sleep score trend
    fig = go.Figure()
    fig.add_hrect(y0=85, y1=100, fillcolor="rgba(63,185,80,0.08)", line_width=0, annotation_text="Excellent")
    fig.add_hrect(y0=70, y1=85, fillcolor="rgba(88,166,255,0.08)", line_width=0, annotation_text="Good")
    fig.add_hrect(y0=0, y1=70, fillcolor="rgba(248,81,73,0.05)", line_width=0, annotation_text="Needs attention")
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["sleep_score"],
        fill="tozeroy", fillcolor="rgba(88,166,255,0.1)",
        line=dict(color="#58A6FF", width=2.5),
        mode="lines+markers", marker=dict(size=5),
        name="Sleep Score"
    ))
    fig.update_layout(
        paper_bgcolor="#0D1117", plot_bgcolor="#0D1117",
        font=dict(color="#8B949E"), height=280,
        margin=dict(l=0, r=0, t=30, b=0),
        title=dict(text="30-Day Sleep Score Trend", font=dict(color="#E6EDF3")),
        yaxis=dict(range=[0, 105], gridcolor="#21262D"),
        xaxis=dict(gridcolor="#21262D"),
    )
    st.plotly_chart(fig, use_container_width=True)
