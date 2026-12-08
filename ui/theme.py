"""A cohesive dark control-room visual system for Streamlit."""

from __future__ import annotations

import streamlit as st


def apply_theme() -> None:
    st.markdown("""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
      html, body, [class*="css"], .stApp { font-family: 'DM Sans', 'Segoe UI', sans-serif; }
      .stApp { background: radial-gradient(circle at 85% -10%, #143B4B 0, transparent 28%), #071923; color: #E9F4F6; }
      header[data-testid="stHeader"] { background: transparent; }
      .block-container { max-width: 1520px; padding-top: 2.1rem; padding-bottom: 4rem; }
      [data-testid="stSidebar"] { background: linear-gradient(180deg, #0B2633, #091D29 70%); border-right: 1px solid #1B4250; }
      [data-testid="stSidebar"] .block-container { padding-top: 1rem; }
      h1,h2,h3,h4 { font-family: 'Space Grotesk', 'Segoe UI', sans-serif; letter-spacing: -.035em; color: #F2FBFC; }
      p, label, .stMarkdown { color: #D6E6EB; }
      .brand { padding: 18px 10px 25px; border-bottom: 1px solid #244450; margin-bottom: 20px; }
      .brand-mark { display: inline-block; background: linear-gradient(135deg,#2FE0B8,#66C5F4); color:#06232C;
                    font-weight:800; border-radius:12px; padding:9px 12px; margin-right:9px; }
      .brand-name { font-family:'Space Grotesk','Segoe UI',sans-serif; font-weight:700; color:#F3FFFF; font-size:1.23rem; }
      .brand-sub { color:#83A6B2; letter-spacing:.18em; font-size:.64rem; margin:10px 0 0 2px; }
      .sidebar-footer { border-top:1px solid #244450; padding:18px 4px 0; margin-top:24px; color:#88ADB8; font-size:.8rem; }
      .live-pill { display:inline-block; border:1px solid #2E7F73; border-radius:30px; padding:5px 10px; color:#69E5C4;
                   background:#123C3C; font-size:.72rem; font-weight:700; letter-spacing:.08em; }
      .page-hero { position:relative; overflow:hidden; border:1px solid #285566; border-radius:24px;
                   background: linear-gradient(112deg, #123849 0%, #102E3D 54%, #0B2535 100%);
                   padding:33px 40px; margin:6px 0 28px; box-shadow:0 20px 50px #04121A55; }
      .hero-orb { position:absolute; right:-50px; top:-125px; width:390px; height:390px; border-radius:50%;
                  background:radial-gradient(circle,#26D8B255,transparent 68%); pointer-events:none; }
      .page-kicker { color:#64E4C4; font-weight:800; font-size:.72rem; letter-spacing:.18em; }
      .page-hero h1 { color:#F7FFFF; font-size:2.55rem; margin:.55rem 0 .65rem; line-height:1.08; }
      .page-hero p { max-width:830px; color:#B7D4DD; font-size:1.05rem; margin:0; }
      .section-title { display:flex; align-items:baseline; justify-content:space-between; gap:20px; margin:26px 0 12px; }
      .section-title h3 { margin:0; font-size:1.32rem; }
      .section-title span { color:#82A7B3; font-size:.82rem; }
      .small-note { color:#8FB0BB; font-size:.83rem; padding:8px 0 15px; }
      [data-testid="stMetric"] { background:linear-gradient(150deg,#102E3B,#0D2734); border:1px solid #25505B;
          border-radius:17px; padding:17px 21px; box-shadow:0 8px 25px #03131A55; }
      [data-testid="stMetricLabel"] { color:#9EC2CB; font-size:.85rem; }
      [data-testid="stMetricValue"] { color:#EFFFFB; font-family:'Space Grotesk','Segoe UI',sans-serif; }
      [data-testid="stMetricDelta"] { color:#60E1B7; }
      [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background:#0C2734;
          border:1px solid #214858; border-radius:16px; padding:8px; }
      [data-testid="stTabs"] button { font-weight:700; }
      .stButton button, .stDownloadButton button { border-radius:11px; border:1px solid #2FC4A4;
          background:linear-gradient(100deg,#1DBD9D,#1A9BB0); color:#04252D; font-weight:800; }
      .stButton button:hover, .stDownloadButton button:hover { color:#002029; border-color:#74F6D8; }
      [data-testid="stAlert"] { border-radius:14px; }
      div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input { border-radius:10px; }
      .eyebrow { color:#63DDBB; letter-spacing:.15em; font-size:.72rem; font-weight:800; }
    </style>
    """, unsafe_allow_html=True)
