"""Record-level retrospective error inspection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import COLORS, MODEL_NAMES, outcome_names, policy_flags
from ui.common import Context, chart_layout, metric_row, model_select, page_header, section, small_note


OUTCOMES = ["Missed fault", "Unnecessary check", "Fault caught", "Correctly unflagged"]


def render(ctx: Context) -> None:
    page_header("Diagnostics / 05", "Error Explorer",
                "Trace exactly which historical records were missed or inspected unnecessarily, then compare their scores across models.", "⌁")
    left, middle, right = st.columns([1, 1, 1], gap="medium")
    with left:
        model = model_select("Inspect model", key="errors_model")
    with middle:
        policy = st.selectbox("Decision policy", ["Frozen threshold", "Top-K budget"], key="errors_policy")
    with right:
        if policy == "Top-K budget":
            budget = st.number_input("Inspection budget", 0, len(ctx.heldout), 20, key="errors_budget")
            threshold = None
        else:
            threshold = float(ctx.bundle.metadata["models"][model]["threshold"])
            st.metric("Frozen threshold", f"{threshold:.4f}")
            budget = None
    scores = ctx.heldout[f"{model}_score"].to_numpy()
    labels = (ctx.heldout.actual_class == "pos").to_numpy(dtype=np.int8)
    flags, ranks = policy_flags(scores, threshold=threshold, budget=budget)
    outcomes = outcome_names(labels, flags)
    counts = {name: int((outcomes == name).sum()) for name in OUTCOMES}
    metric_row([
        ("Missed faults", counts["Missed fault"], "APS-associated records not flagged"),
        ("Unnecessary checks", counts["Unnecessary check"], "Other records flagged"),
        ("Faults caught", counts["Fault caught"], "APS-associated records flagged"),
        ("Official cost", f"{500*counts['Missed fault']+10*counts['Unnecessary check']:,}", "10 FP + 500 FN"),
    ])
    section("Find and inspect records", "All record numbers refer to the official held-out file")
    c1, c2, c3 = st.columns([1.3, 1, 1], gap="medium")
    with c1:
        selected = st.multiselect("Outcome types", OUTCOMES,
                                  default=["Missed fault", "Unnecessary check"], key="errors_types")
    with c2:
        score_range = st.slider("Model score range", 0.0, 1.0, (0.0, 1.0), step=.01,
                                key="errors_scores")
    with c3:
        sort = st.selectbox("Sort records", ["Highest score", "Lowest score", "Queue rank", "Record number"],
                            key="errors_sort")
    records = ctx.heldout.copy()
    records.insert(1, "queue_rank", ranks)
    records["decision_flag"] = flags
    records["outcome"] = outcomes
    records = records[records.outcome.isin(selected) & records[f"{model}_score"].between(*score_range)]
    if sort == "Highest score":
        records = records.sort_values(f"{model}_score", ascending=False, kind="stable")
    elif sort == "Lowest score":
        records = records.sort_values(f"{model}_score", kind="stable")
    elif sort == "Queue rank":
        records = records.sort_values("queue_rank", kind="stable")
    else:
        records = records.sort_values("record_number", kind="stable")
    st.caption(f"{len(records):,} matching records. Scores from all three models are included for comparison.")
    if records.empty:
        st.info("No records match these filters.")
    else:
        display_limit = st.select_slider("Rows to display", options=[20, 50, 100, 250, 500], value=50,
                                         key="errors_limit")
        st.dataframe(records.head(display_limit), hide_index=True, width="stretch", height=400)
        fig = go.Figure()
        colors = {"Missed fault":"#FF8F8F", "Unnecessary check":"#F6B66B",
                  "Fault caught":"#39E1BD", "Correctly unflagged":"#8EA8FF"}
        for outcome in selected:
            group = records[records.outcome == outcome].head(500)
            if not group.empty:
                fig.add_trace(go.Scattergl(x=group.queue_rank, y=group[f"{model}_score"],
                                           mode="markers", name=outcome,
                                           marker=dict(color=colors[outcome], size=7, opacity=.75),
                                           customdata=group.record_number,
                                           hovertemplate="Record %{customdata}<br>Rank %{x:,}<br>Score %{y:.4f}<extra>"+outcome+"</extra>"))
        fig.update_layout(xaxis_title="Rank by selected model", yaxis_title="Model score")
        st.plotly_chart(chart_layout(fig, 360), width="stretch")
        st.download_button("Download filtered records", records.to_csv(index=False).encode("utf-8"),
                           file_name="aps_error_explorer.csv", mime="text/csv")
    small_note("Anonymized sensor columns do not reveal which physical component caused an individual false alarm or missed fault.")
