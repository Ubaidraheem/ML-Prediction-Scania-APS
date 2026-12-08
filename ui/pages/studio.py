"""Validated CSV scoring workspace for labeled or unlabeled batches."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import COLORS, MODEL_NAMES
from src.scoring import budget_metrics, ranked_results, read_batch_csv
from ui.common import Context, SAMPLE, chart_layout, frozen_models, metric_row, model_select, page_header, section, small_note


@st.cache_data(show_spinner="Validating and scoring batch…")
def analyze_bytes(raw: bytes) -> tuple[pd.DataFrame, np.ndarray | None, dict[str, np.ndarray]]:
    bundle = frozen_models()
    x, labels = read_batch_csv(raw, bundle.features)
    return x, labels, bundle.scores(x)


def render(ctx: Context) -> None:
    page_header("Workspace / 07", "Batch Scoring Studio",
                "Bring a sensor CSV, validate its schema, compare all model scores, and export a prioritized inspection plan.", "↗")
    source = st.segmented_control("Choose data source", ["Labeled sample", "Unlabeled sample", "Upload my CSV"],
                                  default="Labeled sample", key="studio_source")
    if source == "Upload my CSV":
        uploaded = st.file_uploader("Upload a UTF-8 CSV with the 170 original sensor columns", type="csv",
                                    key="studio_upload")
        if uploaded is None:
            st.info("The original sensor columns may be in any order. A `class` column is optional; `na` and blank cells are accepted as missing values.")
            template = ctx.sample.drop(columns="class").head(10).to_csv(index=False, na_rep="na")
            st.download_button("Download a 10-record input example", template.encode("utf-8"),
                               file_name="aps_input_example.csv", mime="text/csv")
            return
        raw = uploaded.getvalue()
    elif source == "Unlabeled sample":
        raw = ctx.sample.drop(columns="class").to_csv(index=False, na_rep="na").encode("utf-8")
    else:
        raw = SAMPLE.read_bytes()
    try:
        x, labels, scores = analyze_bytes(raw)
    except (ValueError, UnicodeError) as exc:
        st.error(f"CSV validation failed: {exc}")
        return
    c1, c2, c3 = st.columns([1, 1, 1], gap="medium")
    with c1:
        model = model_select("Queue ranking model", key="studio_model")
    with c2:
        budget = st.slider("Inspection capacity", 0, len(x), min(20, len(x)), key="studio_budget")
    with c3:
        view = st.selectbox("Queue view", ["All top-K records", "Also passes saved threshold"],
                            key="studio_view")
    threshold = float(ctx.bundle.metadata["models"][model]["threshold"])
    results = ranked_results(scores, model, budget, threshold, labels)
    queue = results[results.budget_inspection_flag]
    if view == "Also passes saved threshold":
        queue = queue[queue.threshold_inspection_flag]
    missing = int(x.isna().sum().sum())
    if labels is not None:
        metrics = budget_metrics(labels, scores[model], budget)
        metric_row([
            ("Validated records", f"{len(x):,}", "One score per input record"),
            ("Faults caught", metrics["tp"], "Historical simulation only"),
            ("Faults missed", metrics["fn"], "Historical simulation only"),
            ("Challenge cost", f"{metrics['cost']:,}", "Historical simulation only"),
        ])
        st.info("Historical simulation: labels are known in this batch. Uploads without class labels show no outcome or cost claims.")
    else:
        metric_row([
            ("Validated records", f"{len(x):,}", "One score per input record"),
            ("Inspection queue", f"{budget:,}", "Top K by the selected model"),
            ("Queue share", f"{100*budget/len(x):.1f}%", None),
            ("Missing sensor cells", f"{missing:,}", "Imputed by frozen preprocessing"),
        ])
        st.caption("No class labels were supplied. Faults caught, missed faults, and historical cost cannot be calculated.")
    queue_tab, all_tab, health_tab = st.tabs(["Priority queue", "All ranked records", "Input health"])
    with queue_tab:
        section("Records for inspection", f"{len(queue):,} visible · {budget:,} in top-K queue")
        st.dataframe(queue, hide_index=True, width="stretch", height=430)
        st.download_button("Download complete scored CSV", results.to_csv(index=False).encode("utf-8"),
                           file_name="aps_scored_records.csv", mime="text/csv", key="studio_download")
    with all_tab:
        section("Every scored record", "Stable score rank; input row number preserved")
        st.dataframe(results, hide_index=True, width="stretch", height=440)
        fig = go.Figure(go.Scattergl(x=results["rank"], y=results[f"{model}_score"], mode="markers",
                                     marker=dict(color=COLORS[model], size=5, opacity=.65),
                                     hovertemplate="Rank %{x:,}<br>Score %{y:.4f}<extra></extra>"))
        fig.update_layout(xaxis_title="Queue rank", yaxis_title=f"{MODEL_NAMES[model]} score")
        st.plotly_chart(chart_layout(fig, 300), width="stretch")
    with health_tab:
        section("Schema validation", "Aligned to the 170-feature frozen model schema")
        st.success(f"All {len(ctx.bundle.features)} required sensor columns are present and numeric or missing.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Input records", len(x)); c2.metric("Sensor columns", len(x.columns)); c3.metric("Missing cells", missing)
        missing_frame = x.isna().sum().sort_values(ascending=False).head(25)
        st.dataframe(pd.DataFrame({"Sensor": missing_frame.index,
                                   "Missing rows": missing_frame.values,
                                   "Missing share %": (100 * missing_frame.values / len(x)).round(2)}),
                     hide_index=True, width="stretch")
        with st.expander("Preview original sensor values"):
            st.dataframe(x.head(20), hide_index=True, width="stretch")
    small_note("The saved threshold flag and the capacity-based queue flag are separate decisions. Model scores are not calibrated failure probabilities.")
