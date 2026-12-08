"""Theme engine, reusable UI components (KPI cards, headers, recommendation cards) and Plotly styling."""
import html

import streamlit as st

PALETTE = ["#6366F1", "#22D3EE", "#F59E0B", "#10B981", "#EF4444", "#EC4899", "#8B5CF6"]
PLATFORM_COLORS = {"Instagram": "#E1306C", "YouTube": "#FF0000", "Facebook": "#1877F2"}
SENTIMENT_COLORS = {"Positive": "#10B981", "Neutral": "#94A3B8", "Negative": "#EF4444"}
PRIORITY_COLORS = {"High": "#EF4444", "Medium": "#F59E0B", "Low": "#10B981"}

THEMES = {
    "Dark": {"bg": "#0B1120", "surface": "#111A2E", "text": "#E2E8F0",
             "muted": "#94A3B8", "border": "#22304A", "plotly": "plotly_dark"},
    "Light": {"bg": "#F4F6FB", "surface": "#FFFFFF", "text": "#0F172A",
              "muted": "#64748B", "border": "#E2E8F0", "plotly": "plotly_white"},
}


def get_theme_name():
    """Currently selected theme ('Dark' or 'Light')."""
    return st.session_state.get("theme", "Dark")


def apply_theme(theme_name):
    """Inject CSS for the chosen theme (background, cards, typography)."""
    t = THEMES.get(theme_name, THEMES["Dark"])
    st.markdown(
        f"""
<style>
.stApp {{ background-color: {t['bg']}; }}
.block-container {{ max-width: 1500px; padding-top: 2.5rem; }}
[data-testid="stMetric"], [data-testid="stDataFrame"] {{ border-radius: 12px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{ padding: 3px 0; }}
section[data-testid="stSidebar"] {{ background-color: {t['surface']}; border-right: 1px solid {t['border']}; }}
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp div[data-testid="stMarkdownContainer"] {{ color: {t['text']}; }}
.kpi-card {{ background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 14px;
  padding: 18px 20px; box-shadow: 0 6px 18px rgba(0,0,0,0.12); margin-bottom: 12px; }}
.kpi-label {{ color: {t['muted']}; font-size: 0.82rem; text-transform: uppercase; letter-spacing: .06em; }}
.kpi-value {{ color: {t['text']}; font-size: 1.75rem; font-weight: 700; margin-top: 4px; }}
.kpi-delta {{ font-size: .85rem; color: #10B981; margin-top: 2px; }}
.section-title {{ font-size: 1.6rem; font-weight: 750; color: {t['text']}; margin: 4px 0 2px 0; }}
.section-sub {{ color: {t['muted']}; margin-bottom: 16px; font-size: .95rem; }}
.rec-card {{ background: {t['surface']}; border: 1px solid {t['border']}; border-radius: 12px;
  padding: 14px 18px; margin-bottom: 12px; }}
.rec-area {{ color: {t['muted']}; font-size: .8rem; margin-left: 8px; text-transform: uppercase; letter-spacing: .05em; }}
.rec-title {{ color: {t['text']}; font-weight: 650; font-size: 1.05rem; margin-top: 6px; }}
.rec-detail {{ color: {t['text']}; opacity: .85; margin-top: 4px; font-size: .92rem; }}
.rec-action {{ color: #818CF8; margin-top: 6px; font-size: .92rem; font-weight: 500; }}
.badge {{ color: #fff; font-size: .72rem; font-weight: 700; padding: 3px 9px; border-radius: 999px; }}
</style>
""",
        unsafe_allow_html=True,
    )


def kpi_card(label, value, delta=None, icon=""):
    """Render a KPI card with label, value and an optional delta line."""
    delta_html = f'<div class="kpi-delta">{html.escape(str(delta))}</div>' if delta else ""
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{icon} {html.escape(str(label))}</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>{delta_html}</div>',
        unsafe_allow_html=True,
    )


def section_header(title, subtitle=""):
    """Page title with a muted subtitle."""
    st.markdown(
        f'<div class="section-title">{html.escape(title)}</div>'
        f'<div class="section-sub">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def recommendation_card(item):
    """Render one actionable recommendation with a coloured priority badge."""
    color = PRIORITY_COLORS.get(item["priority"], "#6366F1")
    markup = (
        f'<div class="rec-card" style="border-left: 4px solid {color};">'
        f'<span class="badge" style="background:{color}">{html.escape(item["priority"])} priority</span>'
        f'<span class="rec-area">{html.escape(item["area"])}</span>'
        f'<div class="rec-title">{html.escape(item["title"])}</div>'
        f'<div class="rec-detail">{html.escape(item["detail"])}</div>'
        f'<div class="rec-action">&rarr; {html.escape(item["action"])}</div>'
        "</div>"
    )
    st.markdown(markup, unsafe_allow_html=True)


def style_fig(fig, height=380):
    """Apply the active theme to a Plotly figure."""
    fig.update_layout(
        template=THEMES[get_theme_name()]["plotly"],
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, x=0),
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig
