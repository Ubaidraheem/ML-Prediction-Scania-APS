"""Training-data completeness and sample feature exploration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.common import Context, chart_layout, metric_row, page_header, section, small_note


def render(ctx: Context) -> None:
    page_header("Data intelligence / 06", "Sensor Data Observatory",
                "Inspect class imbalance, training missingness, and the distribution of anonymized sensor signals in a historical sample.", "◎")
    meta = ctx.bundle.metadata
    missing = pd.DataFrame({"feature": list(meta["missing_by_feature"]),
                            "missing_rows": list(meta["missing_by_feature"].values())})
    missing["missing_pct"] = 100 * missing.missing_rows / meta["rows"]
    metric_row([
        ("Training records", f"{meta['rows']:,}", None),
        ("Sensor features", f"{len(meta['features']):,}", None),
        ("APS positives", f"{meta['class_balance']['pos']:,}", "1.67% of training records"),
        ("Missing sensor cells", f"{meta['missing_cells']:,}", "Across the 60,000-row training file"),
    ])
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        section("Missingness map", "Official training set · 170 features")
        c1, c2 = st.columns(2)
        top_n = c1.slider("Show top N features", 10, len(missing), 30, step=10, key="quality_n")
        floor = c2.slider("Minimum missing share", 0, 100, 0, key="quality_floor")
        ranked = missing[missing.missing_pct >= floor].sort_values("missing_pct", ascending=False).head(top_n)
        fig = go.Figure(go.Bar(x=ranked.feature, y=ranked.missing_pct,
                               marker=dict(color=ranked.missing_pct, colorscale=[[0,"#1D7F90"],[1,"#F6B66B"]]),
                               hovertemplate="%{x}<br>%{y:.1f}% missing<extra></extra>"))
        fig.update_layout(xaxis_title="Anonymized feature", yaxis_title="Training rows missing (%)")
        st.plotly_chart(chart_layout(fig, 410), width="stretch")
    with right:
        section("Class balance", "Training records")
        fig = go.Figure(go.Pie(labels=["APS-associated", "Other failure"],
                               values=[meta["class_balance"]["pos"], meta["class_balance"]["neg"]],
                               marker=dict(colors=["#39E1BD", "#496B80"]), hole=.72,
                               textinfo="label+percent"))
        fig.update_layout(showlegend=False, annotations=[dict(text="60K<br>records", x=.5,y=.5,
                                                              font=dict(size=22,color="#EFFFFF"),showarrow=False)])
        st.plotly_chart(chart_layout(fig, 300), width="stretch")
        st.info("All features are anonymized. Their codes support numeric analysis but not a physical explanation of a truck component.")
    section("Sensor lens", "Distribution from the 1,000-row reviewer sample")
    c1, c2, c3 = st.columns([1.5, 1, 1], gap="medium")
    with c1:
        feature = st.selectbox("Inspect sensor feature", meta["features"], key="quality_feature")
    with c2:
        transform = st.selectbox("Value scale", ["Original", "Signed log1p"], key="quality_scale")
    with c3:
        clip = st.slider("Upper display percentile", 80, 100, 99, key="quality_clip")
    sample = ctx.sample[["class", feature]].copy()
    numeric = pd.to_numeric(sample[feature], errors="coerce")
    observed = numeric.dropna()
    upper = float(np.percentile(observed, clip)) if len(observed) else 0.0
    values = numeric.clip(upper=upper)
    if transform == "Signed log1p":
        values = np.sign(values) * np.log1p(np.abs(values))
    sample["display_value"] = values
    fig = go.Figure()
    for klass, name, color in [("neg", "Other failure", "#8EA8FF"),
                                ("pos", "APS-associated", "#39E1BD")]:
        group = sample.loc[sample["class"] == klass, "display_value"].dropna()
        fig.add_trace(go.Histogram(x=group, name=name, marker_color=color,
                                   histnorm="probability", opacity=.65, nbinsx=45))
    fig.update_layout(barmode="overlay", xaxis_title=f"{feature} · {transform.lower()} display",
                      yaxis_title="Share within class")
    st.plotly_chart(chart_layout(fig, 380), width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Training missing", f"{int(missing.loc[missing.feature==feature,'missing_rows'].iloc[0]):,}")
    c2.metric("Sample observed", f"{len(observed):,} / {len(sample):,}")
    c3.metric("Sample median", "n/a" if not len(observed) else f"{observed.median():,.2f}")
    with st.expander("Browse all feature completeness values"):
        st.dataframe(missing.sort_values("missing_pct", ascending=False), hide_index=True, width="stretch", height=360)
    small_note("Display clipping and signed-log transformation only affect this chart; the frozen model and saved preprocessing are unchanged.")
