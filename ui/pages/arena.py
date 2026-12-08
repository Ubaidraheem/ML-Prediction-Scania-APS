"""Model quality, ranking, score distributions, and threshold decisions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve

from src.analytics import COLORS, MODEL_NAMES
from src.train import confusion
from ui.common import Context, chart_layout, metric_row, model_select, page_header, section, small_note


def render(ctx: Context) -> None:
    page_header("Diagnostics / 04", "Model Arena",
                "Compare all three frozen models, inspect precision–recall behavior, and test how a different cutoff changes historical outcomes.", "◇")
    development = {row["model"]: row for row in ctx.development_report["comparison"]}
    heldout = {row["model"]: row for row in ctx.heldout_report["comparison"]}
    rows = []
    for name in MODEL_NAMES:
        rows.append({"Model": MODEL_NAMES[name], "Development cost": development[name]["cost"],
                     "Held-out cost": heldout[name]["cost"],
                     "Held-out AP": round(heldout[name]["average_precision"], 4),
                     "Frozen threshold": round(heldout[name]["threshold"], 4),
                     "Faults missed": heldout[name]["fn"]})
    section("Frozen model scorecard", "Choice made on development data")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    labels = (ctx.heldout.actual_class == "pos").to_numpy(dtype=np.int8)
    pr_tab, distribution_tab, threshold_tab = st.tabs(["Precision–recall", "Score distributions", "Threshold studio"])
    with pr_tab:
        left, right = st.columns([2, 1], gap="large")
        with left:
            section("Precision–recall profiles", "Official held-out rankings")
            fig = go.Figure()
            for name in MODEL_NAMES:
                precision, recall, _ = precision_recall_curve(labels, ctx.heldout[f"{name}_score"])
                points = np.unique(np.r_[np.arange(0, len(recall), max(1,len(recall)//600)), len(recall)-1])
                fig.add_trace(go.Scatter(x=recall[points], y=precision[points], mode="lines",
                                         name=MODEL_NAMES[name], line=dict(color=COLORS[name], width=3)))
            fig.update_layout(xaxis_title="Recall · share of APS faults caught",
                              yaxis_title="Precision · share of flags that were APS faults")
            fig.update_xaxes(range=[0, 1]); fig.update_yaxes(range=[0, 1])
            st.plotly_chart(chart_layout(fig, 440), width="stretch")
        with right:
            section("Average precision", "Higher is better")
            for name in MODEL_NAMES:
                st.metric(MODEL_NAMES[name], f"{heldout[name]['average_precision']:.3f}")
            st.caption("Average precision summarizes the full score ranking; it is separate from the cost of a chosen threshold or budget.")
    with distribution_tab:
        selected = model_select("Inspect model score distributions", key="arena_distribution_model")
        section("Model scores by historical class", "Overlaid normalized histograms")
        scores = ctx.heldout[f"{selected}_score"].to_numpy()
        fig = go.Figure()
        for value, name, color in [(0, "Other failures", "#8EA8FF"), (1, "APS-associated failures", "#39E1BD")]:
            fig.add_trace(go.Histogram(x=scores[labels == value], name=name, marker_color=color,
                                       opacity=.68, histnorm="probability", nbinsx=45))
        fig.update_layout(barmode="overlay", xaxis_title="Model score", yaxis_title="Share within class")
        st.plotly_chart(chart_layout(fig, 420), width="stretch")
        st.caption("The plotted values are model scores, not calibrated probabilities.")
    with threshold_tab:
        model = model_select("Threshold model", key="arena_threshold_model")
        frozen = float(ctx.bundle.metadata["models"][model]["threshold"])
        threshold = st.slider("Explore score cutoff", 0.0, 1.0, float(round(frozen, 3)), step=.001,
                              key=f"arena_threshold_{model}")
        values = ctx.heldout[f"{model}_score"].to_numpy()
        metrics = confusion(labels, values, threshold)
        metric_row([
            ("Faults caught", metrics["tp"], None),
            ("False alarms", metrics["fp"], None),
            ("Missed faults", metrics["fn"], None),
            ("Exploratory cost", f"{metrics['cost']:,}", "Official 10/500 penalty weights"),
        ])
        left, right = st.columns([1, 1.3], gap="large")
        with left:
            section("Outcome matrix", "Known class × inspection flag")
            fig = go.Figure(go.Heatmap(z=[[metrics["tn"], metrics["fp"]],
                                           [metrics["fn"], metrics["tp"]]],
                                       x=["No flag", "Flag inspection"],
                                       y=["Other failure", "APS failure"],
                                       text=[[metrics["tn"], metrics["fp"]],
                                             [metrics["fn"], metrics["tp"]]],
                                       texttemplate="%{text:,}", textfont=dict(size=20),
                                       colorscale=[[0,"#112E3B"],[1,"#32D8B4"]], showscale=False))
            st.plotly_chart(chart_layout(fig, 330), width="stretch")
        with right:
            section("Saved decision vs explored decision", "The frozen threshold remains in the artifact")
            original = confusion(labels, values, frozen)
            table = pd.DataFrame([
                {"Policy": "Frozen threshold", "Cutoff": frozen, "Faults caught": original["tp"],
                 "False alarms": original["fp"], "Missed faults": original["fn"], "Cost": original["cost"]},
                {"Policy": "Explored cutoff", "Cutoff": threshold, "Faults caught": metrics["tp"],
                 "False alarms": metrics["fp"], "Missed faults": metrics["fn"], "Cost": metrics["cost"]},
            ])
            st.dataframe(table, hide_index=True, width="stretch")
            st.info("This threshold slider is retrospective analysis of the held-out set. It does not overwrite the frozen model or its published threshold.")
    small_note("Development results selected each model threshold. Held-out curves and what-if controls are descriptive; no model is retrained here.")
