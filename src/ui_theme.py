"""Editorial light-theme CSS and minimal reusable UI components for RainCast."""

from __future__ import annotations

import html
import streamlit as st

from config.settings import THEME

CATEGORY_STYLES = {
    "No Rain": ("#F1EFE9", "#5F5D56", "#DEDAD0"),
    "Light": ("#EBF3F9", "#3B6482", "#C9DFEE"),
    "Moderate": ("#E4ECF2", "#2C4D65", "#B8CAD8"),
    "Heavy": ("#DDE5EC", "#1D3243", "#A4B7C7"),
}


def inject_editorial_css() -> None:
    """Inject refined warm-ivory typography, subtle card borders, and slim sidebar styling."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap');

        :root {{
            --rc-bg: {THEME["bg_primary"]};
            --rc-sidebar: {THEME["bg_sidebar"]};
            --rc-card: {THEME["bg_card"]};
            --rc-subtle: {THEME["bg_subtle"]};
            --rc-border: {THEME["border"]};
            --rc-text: {THEME["text_primary"]};
            --rc-muted: {THEME["text_secondary"]};
            --rc-powder: {THEME["accent_powder"]};
            --rc-slate: {THEME["accent_slate"]};
            --rc-deep: {THEME["accent_deep"]};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--rc-text);
        }}

        .stApp {{
            background-color: var(--rc-bg);
        }}

        /* Generous, calm main layout */
        .block-container {{
            max-width: 1120px;
            padding-top: 2.2rem;
            padding-bottom: 3.5rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
        }}

        /* Slim, understated sidebar */
        section[data-testid="stSidebar"] {{
            background-color: var(--rc-sidebar);
            border-right: 1px solid var(--rc-border);
            min-width: 232px !important;
            max-width: 248px !important;
        }}

        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.5rem;
            padding-left: 1rem;
            padding-right: 1rem;
        }}

        .rc-brand {{
            font-family: 'Newsreader', Georgia, serif;
            font-size: 1.55rem;
            font-weight: 500;
            letter-spacing: -0.02em;
            color: var(--rc-text);
            margin-bottom: 0.1rem;
            line-height: 1.15;
        }}

        .rc-brand-sub {{
            font-size: 0.77rem;
            color: var(--rc-muted);
            letter-spacing: 0.01em;
            margin-bottom: 1.15rem;
        }}

        .rc-page-title {{
            font-family: 'Newsreader', Georgia, serif;
            font-size: 2.05rem;
            font-weight: 500;
            letter-spacing: -0.02em;
            color: var(--rc-text);
            margin: 0 0 0.3rem 0;
            line-height: 1.18;
        }}

        .rc-page-subtitle {{
            font-size: 0.94rem;
            color: var(--rc-muted);
            margin: 0 0 1.65rem 0;
            line-height: 1.5;
        }}

        .rc-section-title {{
            font-family: 'Newsreader', Georgia, serif;
            font-size: 1.25rem;
            font-weight: 500;
            color: var(--rc-text);
            margin: 1.75rem 0 0.75rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid var(--rc-border);
        }}

        .rc-card {{
            background-color: var(--rc-card);
            border: 1px solid var(--rc-border);
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 1px 3px rgba(28, 35, 43, 0.04);
            margin-bottom: 0.85rem;
        }}

        .rc-metric-label {{
            font-size: 0.75rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--rc-muted);
            margin-bottom: 0.35rem;
        }}

        .rc-metric-value {{
            font-size: 1.55rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            color: var(--rc-text);
            line-height: 1.2;
            margin-bottom: 0.2rem;
        }}

        .rc-metric-sub {{
            font-size: 0.80rem;
            color: var(--rc-muted);
            line-height: 1.35;
        }}

        .rc-badge {{
            display: inline-block;
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
            letter-spacing: 0.01em;
        }}

        .rc-notice {{
            background-color: var(--rc-subtle);
            border: 1px solid var(--rc-border);
            border-radius: 8px;
            padding: 0.8rem 1rem;
            font-size: 0.86rem;
            color: var(--rc-muted);
            line-height: 1.5;
            margin: 0.65rem 0 1rem 0;
        }}

        .rc-bullet-list {{
            margin: 0.35rem 0 0 0;
            padding-left: 1.15rem;
        }}

        .rc-bullet-list li {{
            margin-bottom: 0.55rem;
            font-size: 0.92rem;
            color: var(--rc-text);
            line-height: 1.55;
        }}

        .rc-sidebar-foot {{
            font-size: 0.76rem;
            color: var(--rc-muted);
            line-height: 1.45;
            padding-top: 0.75rem;
            border-top: 1px solid var(--rc-border);
            margin-top: 1rem;
        }}

        /* Subtle styling for bordered Streamlit containers */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--rc-card);
            border-color: var(--rc-border);
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(28, 35, 43, 0.04);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render an understated editorial header at the top of a page."""
    st.markdown(
        f'<h1 class="rc-page-title">{html.escape(title)}</h1>'
        f'<p class="rc-page-subtitle">{html.escape(subtitle)}</p>',
        unsafe_allow_html=True,
    )


def render_section_header(title: str) -> None:
    """Render a refined section divider heading."""
    st.markdown(f'<h2 class="rc-section-title">{html.escape(title)}</h2>', unsafe_allow_html=True)


def render_metric_card(label: str, value: str, subtitle: str = "", badge: str | None = None) -> None:
    """Render a clean ivory-card KPI block with tabular numerals."""
    badge_html = f'<div style="margin-top:0.4rem;">{category_badge_html(badge)}</div>' if badge else ""
    sub_html = f'<div class="rc-metric-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="rc-card">
            <div class="rc-metric-label">{html.escape(label)}</div>
            <div class="rc-metric-value">{html.escape(value)}</div>
            {sub_html}
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def category_badge_html(category: str) -> str:
    """Return subtle HTML pill for a rainfall category."""
    bg, fg, border = CATEGORY_STYLES.get(category, ("#F1EFE9", "#4A5568", "#DEDAD0"))
    return (
        f'<span class="rc-badge" style="background:{bg}; color:{fg}; border:1px solid {border};">'
        f"{html.escape(category)}</span>"
    )


def render_notice(text: str) -> None:
    """Render a subtle informational banner without bright alert noise."""
    st.markdown(f'<div class="rc-notice">{html.escape(text)}</div>', unsafe_allow_html=True)
