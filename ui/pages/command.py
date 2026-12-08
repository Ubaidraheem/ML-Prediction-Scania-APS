"""Executive overview of the frozen held-out evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import COLORS, MODEL_NAMES, budget_curve
from ui.common import Context, chart_layout, metric_row, page_header, section, small_note


def render(ctx: Context) -> None:
    page_header("Decision intelligence / 01", "APS Control Center",
                "A live view of the frozen benchmark: model quality, inspection capacity, and the cost of missed APS faults.", "✦")
    report = ctx.heldout_report
    selected = ctx.bundle.selected
    selected_row = next(row for row in report["comparison"] if row["model"] == selected)
    metric_row([
        ("Historical records", f"{report['test_rows']:,}", "Official held-out set"),
        ("APS-associated faults", f"{report['test_positives']:,}", "Known positive records"),
        ("Selected model cost", f"{selected_row['cost']:,}", "Frozen threshold, challenge units"),
        ("Average precision", f"{selected_row['average_precision']:.3f}", "Held-out ranking quality"),
    ])

    left, right = st.columns([1.3, 1], gap="large")
    with left:
        section("Choose an inspection capacity", "Full held-out historical simulation")
        budget = st.slider("Trucks the workshop can inspect", 0, len(ctx.heldout), 20,
                           key="overview_budget")
        labels = (ctx.heldout["actual_class"] == "pos").to_numpy(dtype=np.int8)
        names = ["gradient_boosted_trees", "keras_mlp"]
        rows = []
        for name in names:
            curve = budget_curve(labels, ctx.heldout[f"{name}_score"].to_numpy())
            point = curve.iloc[budget]
            rows.append({"Model": MODEL_NAMES[name], "Faults caught": int(point.tp),
                         "Missed faults": int(point.fn), "Unnecessary checks": int(point.fp),
                         "Official cost": int(point.cost)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Top K records by model score; equal scores keep input order. Cost uses 10 per unnecessary check and 500 per missed fault.")
    with right:
        section("Frozen policy leaderboard", "Lower official cost wins")
        trained = [row for row in report["comparison"] if row["model"] in MODEL_NAMES]
        fig = go.Figure()
        for row in sorted(trained, key=lambda item: item["cost"], reverse=True):
            fig.add_trace(go.Bar(x=[row["cost"]], y=[MODEL_NAMES[row["model"]]],
                                 orientation="h", marker_color=COLORS[row["model"]],
                                 name=MODEL_NAMES[row["model"]],
                                 hovertemplate="%{y}: %{x:,} units<extra></extra>"))
        fig.update_layout(showlegend=False, xaxis_title="Challenge cost", bargap=.32)
        st.plotly_chart(chart_layout(fig, 280), width="stretch")

    section("What changes as capacity grows?", "Frozen boosted-tree ranking · official costs")
    labels = (ctx.heldout["actual_class"] == "pos").to_numpy(dtype=np.int8)
    curve = budget_curve(labels, ctx.heldout[f"{selected}_score"].to_numpy())
    sampled = curve.iloc[np.unique(np.r_[np.arange(0, len(curve), 80), budget, len(curve)-1])]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sampled.budget, y=sampled.cost, mode="lines", name="Official cost",
                             line=dict(color=COLORS[selected], width=4), fill="tozeroy",
                             fillcolor="rgba(57,225,189,.10)",
                             hovertemplate="Capacity %{x:,}<br>Cost %{y:,}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[budget], y=[int(curve.iloc[budget].cost)], mode="markers",
                             name="Your capacity", marker=dict(size=13, color="#F6B66B", line=dict(width=2,color="#FFF"))))
    fig.update_layout(xaxis_title="Records inspected", yaxis_title="Challenge cost")
    fig.update_xaxes(range=[-150, len(ctx.heldout) + 800])
    st.plotly_chart(chart_layout(fig, 340), width="stretch")
    small_note("Retrospective analysis of the official held-out set. Moving the capacity control does not change the frozen model or its saved threshold.")

