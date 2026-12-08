"""CabCast responsive hybrid urban command-center visual system."""

GLOBAL_CSS = """
<style>
:root {
  --cc-navy:#111c24; --cc-slate:#1b2a34; --cc-teal:#087b68; --cc-mint:#31c6a4;
  --cc-amber:#e2a936; --cc-ink:#15232c; --cc-body:#31434d; --cc-muted:#687984;
  --cc-line:#dce4e7; --cc-paper:#f4f7f7; --cc-white:#fff;
}
html, body, [class*="css"] { font-family:Inter,"Segoe UI",Arial,sans-serif; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background:var(--cc-paper)!important; color:var(--cc-ink)!important;
}
[data-testid="stHeader"] { background:rgba(244,247,247,.94)!important; }
[data-testid="stToolbar"] { display:none!important; }
[data-testid="stMainBlockContainer"], .block-container {
  width:100%; max-width:1600px; padding:1.25rem clamp(1rem,3vw,2.6rem) 3rem;
}
[data-testid="stMain"] h1,[data-testid="stMain"] h2,[data-testid="stMain"] h3,
[data-testid="stMain"] h4 { color:var(--cc-ink)!important; opacity:1!important; overflow-wrap:anywhere; }
[data-testid="stMain"] h1 { font-size:clamp(1.75rem,2.5vw,2.3rem); line-height:1.17; font-weight:740; letter-spacing:-.04em; margin:.2rem 0 .45rem; }
[data-testid="stMain"] h2 { font-size:1.2rem; line-height:1.35; font-weight:700; letter-spacing:-.02em; }
[data-testid="stMain"] p,[data-testid="stMain"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] { color:var(--cc-body)!important; line-height:1.58; overflow-wrap:anywhere; }
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] * { color:#5d6e78!important; line-height:1.45; }
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] * { color:var(--cc-ink)!important; opacity:1!important; line-height:1.4; }

/* Persistent dark navigation rail */
[data-testid="stSidebar"] { background:var(--cc-navy)!important; border-right:1px solid #293943; }
[data-testid="stSidebar"] > div:first-child { background:transparent!important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color:#bcc9ce!important; }
.cc-sidebar-brand { padding:.55rem .15rem 1.3rem; }
.cc-logo { color:#f7fbfb; font-size:1.38rem; line-height:1.1; font-weight:820; letter-spacing:.15em; }
.cc-logo span { color:var(--cc-mint); }
.cc-sidebar-subtitle { color:#aebdc3; font:600 .62rem/1.5 "Cascadia Code",Consolas,monospace; letter-spacing:.1em; margin-top:.45rem; }
.cc-nav-label,.cc-eyebrow { color:#6c7c85; font:650 .68rem/1.4 "Cascadia Code",Consolas,monospace; letter-spacing:.105em; text-transform:uppercase; }
[data-testid="stSidebar"] .cc-nav-label { color:#94a4aa!important; padding:.25rem .45rem .55rem; }
[data-testid="stSidebar"] [data-testid="stRadio"] > label { display:none; }
[data-testid="stSidebar"] [data-testid="stRadioGroup"] { gap:.22rem; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
  background:transparent; color:#c5d0d4!important; border:1px solid transparent; border-radius:9px;
  min-height:2.8rem; padding:.64rem .75rem; margin:0; transition:background .15s ease,border-color .15s ease;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div { width:100%; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child { display:none!important; }
[data-testid="stSidebar"] [data-testid="stRadioOption"] p { color:#c5d0d4!important; font-size:.91rem; font-weight:550; line-height:1.35; margin:0; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:focus-within { outline:2px solid var(--cc-mint); outline-offset:2px; }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] { background:#20313b!important; border-color:#344852; box-shadow:inset 3px 0 var(--cc-mint); }
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p { color:#f3fffb!important; font-weight:700; }
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover { background:#1a2a33!important; }
.cc-sidebar-divider { height:1px; background:#293a44; margin:1.1rem 0; }
.cc-sidebar-meta { color:#d9e3e5; font:500 .77rem/1.5 "Cascadia Code",Consolas,monospace; }
.cc-history-badge { display:inline-flex; align-items:center; gap:.42rem; padding:.4rem .58rem; margin-top:.62rem;
  border:1px solid #66532e; border-radius:5px; background:#2b281f; color:#f2c65e; font:700 .62rem/1 "Cascadia Code",Consolas,monospace; letter-spacing:.075em; }
.cc-history-badge:before { content:""; width:6px; height:6px; border-radius:50%; background:#e2a936; }
.cc-sidebar-footer { color:#819198; font-size:.68rem; line-height:1.55; }

/* Main workspace masthead and reusable presentation pieces */
.cc-topline { display:flex; justify-content:space-between; align-items:center; gap:1rem; border-bottom:1px solid var(--cc-line); padding:.05rem 0 .82rem; margin-bottom:1.35rem; }
.cc-topline-left { min-width:0; }
.cc-topline-title { color:#273942!important; -webkit-text-fill-color:#273942!important; font-size:.86rem; font-weight:750; letter-spacing:.015em; overflow-wrap:anywhere; }
.cc-topline-title span { color:var(--cc-teal); padding:0 .35rem; }
.cc-status { display:inline-flex; flex:0 0 auto; align-items:center; gap:.48rem; border:1px solid var(--cc-line); border-radius:999px; padding:.42rem .7rem; background:#fff; color:#263a43!important; -webkit-text-fill-color:#263a43!important; font:700 .7rem/1 "Cascadia Code",Consolas,monospace; letter-spacing:.03em; }
.cc-dot { width:7px; height:7px; display:inline-block; border-radius:50%; background:#a66d00; }
.cc-dot.online { background:#087b68; box-shadow:0 0 0 3px #e2f4ef; }
.cc-dot.offline { background:#a66d00; box-shadow:0 0 0 3px #fff0d1; }
.cc-dot.unhealthy { background:#bd850f; box-shadow:0 0 0 3px #fff0d1; }
.cc-page-heading { margin:0 0 1.25rem; }
.cc-page-heading .cc-eyebrow { margin-bottom:.32rem; }
.cc-page-heading p { max-width:78ch; margin:.35rem 0 0; }
.cc-section-label { color:#61727b; font:650 .68rem/1.45 "Cascadia Code",Consolas,monospace; letter-spacing:.085em; text-transform:uppercase; margin:0 0 .55rem; overflow-wrap:anywhere; }
.cc-panel,.cc-panel-dark { box-sizing:border-box; height:auto; min-height:7rem; border-radius:10px; padding:1rem 1.1rem; overflow-wrap:anywhere; }
.cc-panel { background:#fff; border:1px solid var(--cc-line); box-shadow:0 2px 7px rgba(17,36,45,.035); }
.cc-panel-warning { background:#fff9eb; border-color:#ead49f; border-left:3px solid #bd850f; }
.cc-panel-dark { background:var(--cc-navy); border:1px solid #293a44; color:#e6eff0; }
.cc-value { color:var(--cc-ink); font-size:clamp(1.05rem,1.7vw,1.4rem); line-height:1.3; font-weight:740; letter-spacing:-.025em; overflow-wrap:anywhere; }
.cc-panel-dark .cc-value { color:#fff; }
.cc-panel-dark .cc-section-label { color:#bac8cd; }
.cc-panel-dark p { color:#d1dcdf!important; }
.cc-meta { color:#63747d; font:500 .72rem/1.5 "Cascadia Code",Consolas,monospace; overflow-wrap:anywhere; }
.cc-rule { border-top:1px solid var(--cc-line); margin:1.25rem 0; }
.cc-note,.cc-teal-rule { padding:.8rem 1rem; border-radius:7px; line-height:1.55; overflow-wrap:anywhere; }
.cc-note { background:#fff8e8; border:1px solid #eddcb6; border-left:3px solid #bd850f; color:#514327!important; }
.cc-note strong { color:#312817!important; }
.cc-teal-rule { background:#edf8f5; border:1px solid #cce8e0; border-left:3px solid var(--cc-teal); color:#243d39!important; }
.cc-teal-rule strong { color:#15382f!important; }

/* Streamlit metrics, controls, tables and expanders */
[data-testid="stMetric"] { box-sizing:border-box; height:100%; min-width:0; padding:.9rem 1rem; border:1px solid var(--cc-line); border-radius:10px; background:#fff; box-shadow:0 2px 7px rgba(17,36,45,.035); }
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] * { white-space:normal!important; line-height:1.35!important; overflow-wrap:anywhere!important; }
[data-testid="stMetricValue"] { line-height:1.25!important; overflow-wrap:anywhere!important; }
[data-testid="stMetricValue"] .stMarkdownEllipsis { display:block!important; max-height:none!important; overflow:visible!important; text-overflow:clip!important; white-space:normal!important; overflow-wrap:anywhere!important; }
[data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] p { font-size:clamp(1.05rem,1.3vw,1.2rem)!important; line-height:1.3!important; white-space:normal!important; overflow:visible!important; text-overflow:clip!important; overflow-wrap:anywhere!important; word-break:break-word!important; }
[data-testid="stMetricDelta"] { white-space:normal!important; }
[data-testid="stDataFrame"],[data-testid="stTable"] { border:1px solid var(--cc-line); border-radius:8px; overflow:hidden; }
[data-testid="stAppViewContainer"] button,[data-testid="stAppViewContainer"] [data-testid="stLinkButton"] a {
  box-sizing:border-box; max-width:100%; min-height:2.5rem; height:auto; white-space:normal; overflow-wrap:anywhere;
  border-radius:7px!important; font-weight:650!important; line-height:1.35!important;
}
[data-testid="stAppViewContainer"] button[kind="primary"] { background:var(--cc-teal)!important; border-color:var(--cc-teal)!important; color:#fff!important; }
[data-testid="stAppViewContainer"] button:focus-visible,[data-testid="stAppViewContainer"] a:focus-visible { outline:3px solid #14977d!important; outline-offset:2px; }
[data-testid="stAppViewContainer"] input,[data-testid="stAppViewContainer"] textarea,
[data-testid="stAppViewContainer"] [data-baseweb="select"] > div { color:var(--cc-ink)!important; background:#fff!important; border-color:#bdcbd0!important; }
[data-testid="stAppViewContainer"] input::placeholder,[data-testid="stAppViewContainer"] textarea::placeholder { color:#677982!important; opacity:1!important; }
[data-testid="stAppViewContainer"] [role="listbox"],[data-testid="stAppViewContainer"] [role="option"] { color:var(--cc-ink)!important; background:#fff!important; }
[data-testid="stCheckbox"] label,[data-testid="stRadio"] label { align-items:flex-start; line-height:1.4!important; }
[data-testid="stExpander"] { border:1px solid var(--cc-line)!important; border-radius:8px!important; background:#fff; }
[data-testid="stAlert"] { border-radius:8px!important; line-height:1.5!important; }
[data-testid="stAlert"] * { overflow-wrap:anywhere; }
.stPlotlyChart,.stDataFrame { max-width:100%; }
footer { visibility:hidden; }

@media (max-width: 900px) {
  [data-testid="stMainBlockContainer"],.block-container { padding-left:1rem; padding-right:1rem; }
  .cc-topline { align-items:flex-start; }
}
@media (max-width: 640px) {
  .cc-topline { flex-direction:column; gap:.55rem; }
  .cc-status { align-self:flex-start; }
  .cc-page-heading { margin-bottom:1rem; }
  [data-testid="stMetric"] { padding:.75rem; }
}
</style>
"""


def apply_global_styles(st) -> None:
    """Install the shared CabCast theme before rendering dashboard content."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
