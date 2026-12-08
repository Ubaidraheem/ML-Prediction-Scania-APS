"""Model provenance, freeze status, training stages, and reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import COLORS, MODEL_NAMES
from ui.common import Context, ROOT, chart_layout, metric_row, model_select, page_header, section, small_note


def render(ctx: Context) -> None:
    page_header("Governance / 08", "Model Registry",
                "See exactly which models and thresholds are frozen, how training was split, and which files make the result reproducible.", "⬡")
    manifest = json.loads((ROOT / "artifacts" / "frozen_manifest.json").read_text(encoding="utf-8"))
    meta = ctx.bundle.metadata
    metric_row([
        ("Release status", "FROZEN", "Artifact hashes verified when the app loaded"),
        ("Training seed", meta["seed"], None),
        ("Frozen models", len(meta["models"]), None),
        ("Feature schema", len(meta["features"]), None),
    ])
    st.success("Model files, fitted preprocessing, thresholds, metadata, and split indices match the freeze manifest.")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        section("Frozen decision inventory", "Thresholds selected on development rows")
        comparison = {row["model"]: row for row in ctx.heldout_report["comparison"]}
        rows = []
        for name, config in meta["models"].items():
            rows.append({"Model": MODEL_NAMES[name], "Frozen threshold": config["threshold"],
                         "Held-out cost": comparison[name]["cost"],
                         "Held-out missed faults": comparison[name]["fn"],
                         "Selected for demo": "Yes" if name == meta["intended_demo_model"] else "No"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with right:
        section("Training split", "All rows came from the official training CSV")
        split = meta["split_rows"]
        fig = go.Figure(go.Pie(labels=["Fit", "ANN early stop", "Threshold / report"],
                               values=[split["fit"], split["early_stop"], split["threshold_report"]],
                               hole=.68, marker=dict(colors=["#39E1BD", "#8EA8FF", "#F6B66B"]),
                               textinfo="label+percent"))
        fig.update_layout(showlegend=False)
        st.plotly_chart(chart_layout(fig, 285), width="stretch")
    section("Model card", "Fit configuration and artifact locations")
    name = model_select("Open model configuration", key="registry_model")
    config = meta["models"][name]
    c1, c2, c3 = st.columns(3)
    c1.metric("Saved threshold", f"{config['threshold']:.4f}")
    c2.metric("Artifact", config["artifact"])
    c3.metric("Class weighting", "Balanced" if config["class_weight"] == "balanced" else "Custom")
    st.write(f"**Preprocessing:** {config['preprocessing']}")
    if name == "keras_mlp":
        st.write(f"**Network:** 32 → 16 ReLU hidden units → sigmoid score. "
                 f"Validation-loss early stopping restored best weights after {config['epochs_run']} epochs run.")
    elif name == "gradient_boosted_trees":
        st.write("**Estimator:** histogram gradient boosting with 100 iterations, 15 leaves per tree, and L2 regularization.")
    else:
        st.write("**Estimator:** balanced logistic regression with fit-only median imputation and scaling.")
    tab1, tab2, tab3 = st.tabs(["Artifacts", "Reproduce", "Interpretation"])
    with tab1:
        section("Verified file inventory", "SHA-256 values recorded before official test evaluation")
        items = [{"File": path, "SHA-256": digest[:16] + "…"} for path, digest in manifest["sha256"].items()]
        st.dataframe(pd.DataFrame(items), hide_index=True, width="stretch")
        st.download_button("Download freeze manifest", json.dumps(manifest, indent=2).encode("utf-8"),
                           file_name="frozen_manifest.json", mime="application/json")
    with tab2:
        st.markdown("#### Run the dashboard in Git Bash")
        st.code("./.venv/Scripts/python.exe -m streamlit run app.py", language="bash")
        st.markdown("#### Verify scoring and published development results")
        st.code("./.venv/Scripts/python.exe -m unittest discover -s tests -v\n"
                "./.venv/Scripts/python.exe -m src.verify_development", language="bash")
        st.caption("Full training and held-out evaluation commands are documented in README.md. Refit in a fresh checkout; this release blocks overwriting frozen artifacts.")
    with tab3:
        st.info("`pos` denotes an APS-associated recorded failure. `neg` denotes a recorded failure associated with another component.")
        st.write("Scores are uncalibrated model outputs. A threshold flag and a top-K queue are different decisions. "
                 "Historical labels support retrospective cost calculations; an unlabeled upload does not.")
        st.write("The anonymized feature names do not identify a physical cause, establish roadworthiness, or predict when a truck will break down.")
    small_note("Model selection used the 20% development split. The official test set was opened only after the manifest fixed that choice and every model threshold.")
