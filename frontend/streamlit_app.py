"""Streamlit entry point for the DataPilot workspace.

The frontend is a presentation layer. It talks to the FastAPI backend over
HTTP and never imports backend services, the analysis engine, or AI providers.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit executes this file as a script, so the project root is not
# automatically importable as a package root. Add it once, explicitly.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from frontend.state import initialize_state
from frontend.views import analyst, explorer, history, home, prepare, upload


def main() -> None:
    """Configure the page and run the navigation."""

    st.set_page_config(
        page_title="DataPilot",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    initialize_state()

    navigation = st.navigation(
        [
            st.Page(
                home.render, title="Home", icon="🏠", url_path="home", default=True
            ),
            st.Page(
                upload.render, title="Dataset", icon="📁", url_path="dataset"
            ),
            st.Page(
                explorer.render, title="Explorer", icon="🔍", url_path="explorer"
            ),
            st.Page(
                prepare.render, title="Prepare", icon="🧹", url_path="prepare"
            ),
            st.Page(
                analyst.render, title="Analyst", icon="💬", url_path="analyst"
            ),
            st.Page(
                history.render, title="History", icon="🕘", url_path="history"
            ),
        ]
    )
    navigation.run()


if __name__ == "__main__":
    main()
