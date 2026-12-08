"""Interactive capacity and penalty-weight scenario explorer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import COLORS, MODEL_NAMES, budget_curve
from ui.common import Context, chart_layout, page_header, section, small_note


def render(ctx: Context) -> None:
    page_header("Simulation / 03", "Budget & Cost Lab",
                "Sweep inspection capacity across the full held-out set. Explore official cost or test a clearly labeled custom penalty scenario.", "◈")
    labels = (ctx.heldout.actual_class == "pos").to_numpy(dtype=np.int8)
    top = st.columns([1.15, 1, 1, 1], gap="medium")
    with top[0]:
        budget = st.slider("Inspection capacity", 0, len(labels), 20, key="lab_budget")
    with top[1]:
        expanded = st.number_input("Additional capacity to compare", 1, 2000, 80, key="lab_expand")
    with top[2]:
        fp_cost = st.number_input("Unnecessary check penalty", 0, 1000, 10, key="lab_fp")
    with top[3]:
        fn_cost = st.number_input("Missed fault penalty", 0, 5000, 500, step=10, key="lab_fn")
    official = fp_cost == 10 and fn_cost == 500
    if official:
        st.success("Official challenge cost: 10 per unnecessary check + 500 per missed fault")
    else:
        st.warning("Exploratory scenario cost. The official challenge score and frozen model choice remain unchanged.")

    selected_models = st.multiselect("Compare ranking models", list(MODEL_NAMES),
                                     default=["gradient_boosted_trees", "keras_mlp"],
                                     format_func=lambda name: MODEL_NAMES[name], key="lab_models")
    if not selected_models:
        st.info("Select at least one model to draw the capacity curves.")
        return
    curves = {name: budget_curve(labels, ctx.heldout[f"{name}_score"].to_numpy(),
                                 int(fp_cost), int(fn_cost)) for name in selected_models}
    future_budget = min(len(labels), budget + int(expanded))
    rows = []
    for name, curve in curves.items():
        point, later = curve.iloc[budget], curve.iloc[future_budget]
        rows.append({"Model": MODEL_NAMES[name], "Budget": budget,
                     "Faults caught": int(point.tp), "Missed faults": int(point.fn),
                     "Unnecessary checks": int(point.fp), "Cost": int(point.cost),
                     f"Cost at {future_budget:,}": int(later.cost),
                     "Cost change": int(later.cost - point.cost)})
    section("Capacity decision table", "Same K and cost weights for every model")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        section("Cost frontier", "Lower is better")
        fig = go.Figure()
        for name, curve in curves.items():
            points = curve.iloc[np.unique(np.r_[np.arange(0, len(curve), 60), budget, future_budget, len(curve)-1])]
            fig.add_trace(go.Scatter(x=points.budget, y=points.cost, mode="lines", name=MODEL_NAMES[name],
                                     line=dict(color=COLORS[name], width=3),
                                     hovertemplate="K %{x:,}<br>Cost %{y:,}<extra>"+MODEL_NAMES[name]+"</extra>"))
        fig.add_vline(x=budget, line_dash="dot", line_color="#E7F4F2")
        fig.update_layout(xaxis_title="Records inspected", yaxis_title="Cost units")
        st.plotly_chart(chart_layout(fig, 400), width="stretch")
    with right:
        section("Faults caught", "Historical APS positives in top K")
        fig = go.Figure()
        for name, curve in curves.items():
            points = curve.iloc[np.unique(np.r_[np.arange(0, len(curve), 60), budget, future_budget, len(curve)-1])]
            fig.add_trace(go.Scatter(x=points.budget, y=points.tp, mode="lines", name=MODEL_NAMES[name],
                                     line=dict(color=COLORS[name], width=3),
                                     hovertemplate="K %{x:,}<br>Faults caught %{y:,}<extra>"+MODEL_NAMES[name]+"</extra>"))
        fig.add_hline(y=int(labels.sum()), line_dash="dot", line_color="#7898A6")
        fig.update_layout(xaxis_title="Records inspected", yaxis_title="Faults caught")
        st.plotly_chart(chart_layout(fig, 400), width="stretch")
    section("Best historical capacity under these weights", "Exploratory decision, not a model retune")
    optimum = []
    for name, curve in curves.items():
        index = int(curve.cost.idxmin())
        point = curve.iloc[index]
        optimum.append({"Model": MODEL_NAMES[name], "Minimum-cost capacity": index,
                        "Cost": int(point.cost), "Faults caught": int(point.tp),
                        "Unnecessary checks": int(point.fp), "Missed faults": int(point.fn)})
    st.dataframe(pd.DataFrame(optimum), hide_index=True, width="stretch")
    st.download_button("Export current scenario", pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
                       file_name="inspection_budget_scenario.csv", mime="text/csv")
    small_note("These curves use known labels from the official held-out data. They describe historical rankings and are not forecasts of tomorrow's fleet outcomes.")
