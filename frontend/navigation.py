"""Native cross-page links for the Streamlit workspace.

``st.page_link`` needs the registered ``st.Page`` object: a bare URL path does
not resolve when pages are defined with callables in ``st.navigation``. The
application shell registers the current session's pages once per run, and
views call :func:`page_link` with a stable key. The registry lives in session
state so one browser session never points at another session's page objects;
when a view is rendered outside the full application (for example in an
isolated view test) no pages are registered and the helper renders nothing
instead of raising.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

PAGE_KEYS: tuple[str, ...] = (
    "home",
    "dataset",
    "explorer",
    "prepare",
    "insights",
    "reports",
    "analyst",
    "history",
)

#: Session-state key for this session's registered page objects.
PAGES_KEY = "dp.navigation_pages"


def register_pages(pages: dict[str, Any]) -> None:
    """Remember the current navigation's page objects by short key."""

    st.session_state[PAGES_KEY] = {
        key: pages[key] for key in PAGE_KEYS if key in pages
    }


def page_link(key: str, *, label: str, icon: str | None = None) -> bool:
    """Render a native link to another page, or nothing when unregistered."""

    pages = st.session_state.get(PAGES_KEY)
    if not isinstance(pages, dict):
        return False
    page = pages.get(key)
    if page is None:
        return False
    st.page_link(page, label=label, icon=icon)
    return True


__all__ = ["PAGES_KEY", "PAGE_KEYS", "page_link", "register_pages"]
