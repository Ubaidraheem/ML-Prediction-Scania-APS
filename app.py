"""Scania APS premium portfolio dashboard."""

from __future__ import annotations

import streamlit as st

from ui.common import load_context
from ui.pages import arena, budget_lab, command, errors, planner, quality, registry, studio
from ui.theme import apply_theme


PAGES = {
    "✦  Control Center": command.render,
    "▣  Inspection Planner": planner.render,
    "◈  Budget & Cost Lab": budget_lab.render,
    "◇  Model Arena": arena.render,
    "⌁  Error Explorer": errors.render,
    "◎  Data Observatory": quality.render,
    "↗  Batch Studio": studio.render,
    "⬡  Model Registry": registry.render,
}
SLUGS = {"control": "✦  Control Center", "planner": "▣  Inspection Planner",
         "budget": "◈  Budget & Cost Lab", "arena": "◇  Model Arena",
         "errors": "⌁  Error Explorer", "quality": "◎  Data Observatory",
         "studio": "↗  Batch Studio", "registry": "⬡  Model Registry"}


st.set_page_config(page_title="Scania APS · Decision Intelligence", page_icon="🚚",
                   layout="wide", initial_sidebar_state="expanded")
apply_theme()

with st.sidebar:
    st.markdown("""<div class='brand'><span class='brand-mark'>S</span><span class='brand-name'>Scania APS</span>
        <div class='brand-sub'>DECISION INTELLIGENCE SUITE</div></div>""", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>EXPLORE MODULES</div>", unsafe_allow_html=True)
    requested = SLUGS.get(st.query_params.get("view", "control"), SLUGS["control"])
    page = st.radio("Explore modules", list(PAGES), index=list(PAGES).index(requested),
                    label_visibility="collapsed", key="module")
    st.markdown("""<div class='sidebar-footer'><span class='live-pill'>● FROZEN MODEL RELEASE</span><br><br>
        3 trained models · 170 sensor signals<br>16,000 held-out records · CPU ready<br><br>
        Historical simulations use known labels. Uploaded, unlabeled records show model scores and flags only.
        </div>""", unsafe_allow_html=True)

try:
    context = load_context()
except (FileNotFoundError, ValueError, ImportError) as exc:
    st.error(f"Dashboard data or frozen artifacts are unavailable: {exc}")
    st.info("Install requirements and ensure reports/ and artifacts/ from the frozen release are present.")
    st.stop()

PAGES[page](context)
st.divider()
st.caption("Scania APS fault triage · Portfolio prototype · Scores are uncalibrated model outputs. "
           "Inspection flags do not establish roadworthiness or predict failure timing.")
