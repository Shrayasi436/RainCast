"""RainCast — AI-Powered Rainfall Prediction & Weather Analytics Platform."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import CITIES  # noqa: E402
from src.app_state import get_model_metadata  # noqa: E402
from src.ui_theme import inject_editorial_css  # noqa: E402
from views import comparison, historical, insights_view, model_performance, overview, prediction  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="RainCast · Rainfall Prediction & Weather Analytics",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_editorial_css()

    city_names = list(CITIES.keys())
    if "selected_city" not in st.session_state:
        st.session_state["selected_city"] = "Kolkata"

    def _sync_from_sidebar() -> None:
        chosen = st.session_state["sidebar_city_select"]
        st.session_state["selected_city"] = chosen
        for k in ("pred_city_select", "hist_city_select", "insights_city_select"):
            st.session_state[k] = chosen

    with st.sidebar:
        st.markdown('<div class="rc-brand">RainCast</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="rc-brand-sub">Rainfall Prediction &amp; Weather Analytics</div>',
            unsafe_allow_html=True,
        )

        st.selectbox(
            "Active City",
            city_names,
            index=city_names.index(st.session_state["selected_city"]),
            key="sidebar_city_select",
            on_change=_sync_from_sidebar,
        )

    pages = [
        st.Page(overview.render, title="Overview", url_path="overview", default=True),
        st.Page(prediction.render, title="Rainfall Prediction", url_path="prediction"),
        st.Page(historical.render, title="Historical Analysis", url_path="historical"),
        st.Page(comparison.render, title="Location Comparison", url_path="comparison"),
        st.Page(model_performance.render, title="Model Performance", url_path="model-performance"),
        st.Page(insights_view.render, title="Weather Insights", url_path="insights"),
    ]
    current_page = st.navigation(pages, position="sidebar")

    with st.sidebar:
        try:
            meta = get_model_metadata()
            model_name = meta.get("selected_model", "Random Forest Regressor")
            span = f"{meta['train_date_range'][0][:4]}–{meta['test_date_range'][1][:4]}"
        except Exception:
            model_name = "Random Forest Regressor"
            span = "2016–2026"

        st.markdown(
            f"""
            <div class="rc-sidebar-foot">
                <strong>Dataset:</strong> Open-Meteo ERA5 ({span})<br/>
                <strong>Model:</strong> {model_name}<br/>
                <strong>Cities:</strong> 6 Indian climates
            </div>
            """,
            unsafe_allow_html=True,
        )

    current_page.run()


if __name__ == "__main__":
    main()
