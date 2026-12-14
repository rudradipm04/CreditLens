"""Design system: colours, CSS, small HTML components, Plotly styling."""
import plotly.graph_objects as go
import streamlit as st

INK, MUTED, LINE = "#0F172A", "#64748B", "#E5E7EF"
PRIMARY, GREEN, AMBER, ORANGE, RED = "#4F46E5", "#10B981", "#F59E0B", "#F97316", "#EF4444"
BAND_COLOR = {"Low risk": GREEN, "Moderate risk": AMBER, "High risk": ORANGE, "Very high risk": RED}
DECISION_ICON = {"Approve": "✓", "Approve with conditions": "✓", "Manual review": "!", "Decline": "✕"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
#MainMenu, footer, .stAppDeployButton, [data-testid="stMainMenu"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display:none !important; }}
.block-container {{ max-width: 1240px; padding-top: 4.6rem; padding-bottom: 4rem; }}
h1,h2,h3,h4 {{ letter-spacing:-0.02em; color:{INK}; }}

/* top navigation */
header[data-testid="stHeader"] {{ background: rgba(255,255,255,.9); backdrop-filter: blur(8px); border-bottom:1px solid {LINE}; }}

/* cards */
[class*="st-key-card-"] {{ background:#fff; border:1px solid {LINE}; border-radius:18px; padding:1.3rem 1.4rem;
  box-shadow:0 1px 2px rgba(15,23,42,.04), 0 8px 24px rgba(15,23,42,.04); }}
[class*="st-key-card-"] h3 {{ margin-top:0; font-size:1.05rem; }}

/* hero */
.hero {{ background: linear-gradient(120deg,#312E81 0%,#4F46E5 55%,#7C3AED 100%); color:#fff; border-radius:22px;
  padding:2rem 2.2rem; margin-bottom:1.3rem; position:relative; overflow:hidden; }}
.hero:after {{ content:""; position:absolute; right:-60px; top:-60px; width:260px; height:260px; border-radius:50%;
  background:radial-gradient(circle,rgba(255,255,255,.18),transparent 70%); }}
.hero h1 {{ color:#fff; margin:0 0 .3rem 0; font-size:2rem; font-weight:800; }}
.hero p {{ color:#E0E7FF; margin:0; font-size:1rem; max-width:720px; }}
.hero .tag {{ display:inline-block; font-size:.72rem; font-weight:700; letter-spacing:.12em; text-transform:uppercase;
  background:rgba(255,255,255,.16); padding:.25rem .7rem; border-radius:99px; margin-bottom:.8rem; }}

/* KPI */
.kpi {{ background:#fff; border:1px solid {LINE}; border-radius:16px; padding:1rem 1.1rem; height:100%;
  box-shadow:0 1px 2px rgba(15,23,42,.04); }}
.kpi .l {{ font-size:.74rem; font-weight:600; color:{MUTED}; text-transform:uppercase; letter-spacing:.06em; }}
.kpi .v {{ font-size:1.65rem; font-weight:800; color:{INK}; line-height:1.25; }}
.kpi .s {{ font-size:.78rem; color:{MUTED}; }}

/* verdict */
.verdict {{ border-radius:18px; padding:1.2rem 1.4rem; color:#fff; display:flex; align-items:center; gap:1rem; }}
.verdict .ic {{ width:52px; height:52px; border-radius:50%; background:rgba(255,255,255,.22); display:flex;
  align-items:center; justify-content:center; font-size:1.5rem; font-weight:800; flex:none; }}
.verdict .t {{ font-size:.75rem; letter-spacing:.1em; text-transform:uppercase; opacity:.85; font-weight:600; }}
.verdict .d {{ font-size:1.6rem; font-weight:800; line-height:1.2; }}
.verdict .b {{ font-size:.9rem; opacity:.92; }}

.pill {{ display:inline-block; padding:.18rem .65rem; border-radius:99px; font-size:.75rem; font-weight:700; }}
.reason {{ display:flex; gap:.7rem; align-items:flex-start; padding:.55rem 0; border-bottom:1px solid #F1F2F7; font-size:.92rem; }}
.reason:last-child {{ border-bottom:none; }}
.reason .arrow {{ width:26px; height:26px; border-radius:8px; display:flex; align-items:center; justify-content:center;
  font-weight:800; font-size:.8rem; flex:none; }}
.up {{ background:#FEE2E2; color:{RED}; }} .down {{ background:#D1FAE5; color:#059669; }}
.note {{ font-size:.82rem; color:{MUTED}; }}
.step {{ display:flex; gap:.9rem; padding:.7rem 0; }}
.step .n {{ width:34px; height:34px; border-radius:10px; background:#EEF2FF; color:{PRIMARY}; font-weight:800;
  display:flex; align-items:center; justify-content:center; flex:none; }}
.step b {{ color:{INK}; }} .step span {{ color:{MUTED}; font-size:.9rem; }}

/* inputs */
.stButton>button {{ border-radius:12px; font-weight:600; border:1px solid {LINE}; }}
.stButton>button[kind="primary"] {{ background:{PRIMARY}; border:none; }}
[data-testid="stMetric"] {{ background:#fff; border:1px solid {LINE}; border-radius:14px; padding:.8rem 1rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.4rem; }}
.stTabs [data-baseweb="tab"] {{ border-radius:10px; padding:.4rem 1rem; font-weight:600; }}
.stTabs [aria-selected="true"] {{ background:#EEF2FF; color:{PRIMARY}; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(tag, title, sub):
    st.markdown(f'<div class="hero"><span class="tag">{tag}</span><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def card(key):
    return st.container(key=f"card-{key}")


def kpi(label, value, sub=""):
    st.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>',
                unsafe_allow_html=True)


def kpi_row(items):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        with c:
            kpi(*it)


def style(fig: go.Figure, h=320, legend=False):
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=36, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Inter", color=INK, size=12),
                      showlegend=legend, title_font=dict(size=14, family="Inter"),
                      hoverlabel=dict(font_family="Inter"))
    fig.update_xaxes(gridcolor="#EEF0F6", zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#EEF0F6", zeroline=False, linecolor=LINE)
    return fig


def gauge(p, band, edges):
    lo, mid, hi = edges
    steps = [dict(range=[0, lo * 100], color="#D1FAE5"), dict(range=[lo * 100, mid * 100], color="#FEF3C7"),
             dict(range=[mid * 100, hi * 100], color="#FFEDD5"), dict(range=[hi * 100, 100], color="#FEE2E2")]
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=44, family="Inter", color=INK), valueformat=".1f"),
        gauge=dict(axis=dict(range=[0, 100], tickwidth=0, tickfont=dict(size=10, color=MUTED)),
                   bar=dict(color=BAND_COLOR[band], thickness=0.28), bgcolor="#fff", borderwidth=0, steps=steps)))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=0), paper_bgcolor="rgba(0,0,0,0)")
    return fig
