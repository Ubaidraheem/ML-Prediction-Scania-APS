"""Shared dashboard data, components, and chart styling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.analytics import COLORS, MODEL_NAMES
from src.scoring import FrozenModels


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SAMPLE = ROOT / "samples" / "historical_sample.csv"


@dataclass
class Context:
    bundle: FrozenModels
    heldout: pd.DataFrame
    heldout_report: dict
    development_report: dict
    sample: pd.DataFrame


@st.cache_resource(show_spinner="Loading frozen models…")
def frozen_models() -> FrozenModels:
    return FrozenModels()


@st.cache_data(show_spinner=False)
def snapshot() -> tuple[pd.DataFrame, dict, dict, pd.DataFrame]:
    heldout = pd.read_parquet(REPORTS / "heldout_predictions.parquet")
    heldout_report = json.loads((REPORTS / "heldout.json").read_text(encoding="utf-8"))
    development_report = json.loads((REPORTS / "development.json").read_text(encoding="utf-8"))
    sample = pd.read_csv(SAMPLE, na_values=["na"], low_memory=False)
    if len(heldout) != heldout_report["test_rows"] or int((heldout["actual_class"] == "pos").sum()) != heldout_report["test_positives"]:
        raise ValueError("Held-out prediction snapshot does not match its report")
    return heldout, heldout_report, development_report, sample


def load_context() -> Context:
    heldout, heldout_report, development_report, sample = snapshot()
    return Context(frozen_models(), heldout, heldout_report, development_report, sample)


def label(name: str) -> str:
    return MODEL_NAMES[name]


def model_select(title: str = "Model", key: str | None = None, default: str = "gradient_boosted_trees") -> str:
    names = list(MODEL_NAMES)
    return st.selectbox(title, names, index=names.index(default), format_func=label, key=key)


def page_header(kicker: str, title: str, subtitle: str, icon: str) -> None:
    st.markdown(f"""<div class="page-hero"><div class="hero-orb"></div>
        <div class="page-kicker">{icon} &nbsp; {kicker.upper()}</div>
        <h1>{title}</h1><p>{subtitle}</p></div>""", unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    st.markdown(f"<div class='section-title'><h3>{title}</h3><span>{note}</span></div>",
                unsafe_allow_html=True)


def chart_layout(fig: go.Figure, height: int = 370, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, title=title,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CFDFE7", family="Inter, Segoe UI, sans-serif", size=13),
        margin=dict(l=28, r=24, t=48 if title else 24, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(bgcolor="#123442", font_color="#F5FBFF"),
    )
    fig.update_xaxes(gridcolor="#1C3C4B", zerolinecolor="#1C3C4B")
    fig.update_yaxes(gridcolor="#1C3C4B", zerolinecolor="#1C3C4B")
    return fig


def model_colors(name: str) -> str:
    return COLORS[name]


def metric_row(items: list[tuple[str, str | int | float, str | None]]) -> None:
    columns = st.columns(len(items))
    for column, (name, value, help_text) in zip(columns, items):
        column.metric(name, value, help=help_text)


def small_note(text: str) -> None:
    st.markdown(f"<div class='small-note'>{text}</div>", unsafe_allow_html=True)
