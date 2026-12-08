"""Top-K queue for a selected historical batch."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import MODEL_NAMES, policy_flags, outcome_names
from src.scoring import budget_metrics, read_batch_csv
from ui.common import Context, SAMPLE, chart_layout, metric_row, model_select, page_header, section, small_note


@st.cache_data(show_spinner=False)
def sample_predictions() -> pd.DataFrame:
    from ui.common import frozen_models
    bundle = frozen_models()
    x, labels = read_batch_csv(SAMPLE, bundle.features)
    scores = bundle.scores(x)
    result = pd.DataFrame({"record_number": np.arange(1, len(x) + 1),
                           "actual_class": np.where(labels == 1, "pos", "neg")})
    for name, values in scores.items():
        result[f"{name}_score"] = values
    return result


def render(ctx: Context) -> None:
    page_header("Operations / 02", "Inspection Planner",
                "Build an exact top-K queue, inspect its composition, and export the records a workshop would check.", "▣")
    c1, c2, c3 = st.columns([1.35, 1, 1], gap="medium")
    with c1:
        source = st.selectbox("Historical batch", ["Official held-out set · 16,000", "Reviewer sample · 1,000"],
                              key="planner_source")
    with c2:
        model = model_select("Ranking model", key="planner_model")
    frame = ctx.heldout if source.startswith("Official") else sample_predictions()
    with c3:
        budget = st.number_input("Inspection capacity", min_value=0, max_value=len(frame),
                                 value=min(20, len(frame)), step=1, key="planner_budget")
    labels = (frame.actual_class == "pos").to_numpy(dtype=np.int8)
    scores = frame[f"{model}_score"].to_numpy()
    flags, ranks = policy_flags(scores, budget=int(budget))
    threshold = ctx.bundle.metadata["models"][model]["threshold"]
    metrics = budget_metrics(labels, scores, int(budget))
    metric_row([
        ("Queued for inspection", f"{budget:,}", "Exactly the top K rows"),
        ("APS faults caught", f"{metrics['tp']:,}", "Known APS positives in this queue"),
        ("Faults left uninspected", f"{metrics['fn']:,}", "Known APS positives outside this queue"),
        ("Challenge cost", f"{metrics['cost']:,}", "Official 10/500 cost units"),
    ])
    small_note("Historical simulation. The inspection budget selects exactly K records; the saved threshold is a separate flag in the queue export.")

    left, right = st.columns([1.3, 1], gap="large")
    with left:
        section("Ranked inspection queue", "1-based source record number")
        queue = frame.loc[flags].copy()
        queue.insert(1, "rank", ranks[flags])
        queue["queue_outcome"] = outcome_names(labels[flags], np.ones(int(flags.sum()), dtype=bool))
        queue["saved_threshold_flag"] = scores[flags] >= threshold
        queue = queue.sort_values("rank", kind="stable")
        outcome_filter = st.segmented_control("Show records", ["All", "Faults caught", "Unnecessary checks"],
                                               default="All", key="planner_filter")
        shown = queue
        if outcome_filter == "Faults caught":
            shown = queue[queue.queue_outcome == "Fault caught"]
        elif outcome_filter == "Unnecessary checks":
            shown = queue[queue.queue_outcome == "Unnecessary check"]
        st.dataframe(shown, hide_index=True, width="stretch", height=430)
        st.download_button("Download this inspection queue", queue.to_csv(index=False).encode("utf-8"),
                           file_name="aps_inspection_queue.csv", mime="text/csv")
    with right:
        section("Queue composition", "Known outcomes at this capacity")
        fig = go.Figure(go.Pie(labels=["APS faults", "Other records"],
                               values=[metrics["tp"], metrics["fp"]], hole=.7,
                               marker=dict(colors=["#39E1BD", "#F6B66B"]),
                               textinfo="label+value", sort=False))
        fig.update_layout(showlegend=False, annotations=[dict(text=f"{budget:,}<br>queued", x=.5, y=.5,
                                                              font=dict(size=22,color="#EFFFFF"),showarrow=False)])
        st.plotly_chart(chart_layout(fig, 290), width="stretch")
        st.caption(f"Frozen {MODEL_NAMES[model]} threshold: {threshold:.4f}. "
                   f"It flags {int((scores >= threshold).sum()):,} records across this batch.")

