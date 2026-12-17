"""Sample identity state and native cross-page navigation helpers."""

from __future__ import annotations

from typing import Any

from streamlit.testing.v1 import AppTest

from frontend import navigation
from frontend import samples as samples_module
from frontend import state as state_module


def _metadata(dataset_id: str):
    from frontend.api_client import DatasetColumn, DatasetMetadata

    return DatasetMetadata(
        dataset_id=dataset_id,
        filename="sales.csv",
        file_type="csv",
        row_count=2,
        column_count=1,
        columns=(DatasetColumn(name="region", data_type="object"),),
        created_at="2026-12-15T10:00:00+00:00",
        expires_at="2026-12-15T11:00:00+00:00",
    )


def test_active_sample_is_scoped_to_one_dataset_id() -> None:
    store: dict[str, Any] = {}
    state_module.initialize_state(store)
    first = "a" * 32
    second = "b" * 32
    state_module.set_active_dataset(first, _metadata(first), store)
    state_module.set_active_sample("retail_sales", first, store)

    assert state_module.active_sample_id(first, store) == "retail_sales"
    assert state_module.active_sample_id(second, store) is None

    state_module.set_active_dataset(second, _metadata(second), store)
    assert state_module.active_sample_id(second, store) is None
    assert store[state_module.ACTIVE_SAMPLE] is None


def test_clearing_the_dataset_clears_the_sample_tag() -> None:
    store: dict[str, Any] = {}
    state_module.initialize_state(store)
    dataset_id = "a" * 32
    state_module.set_active_dataset(dataset_id, _metadata(dataset_id), store)
    state_module.set_active_sample("support_operations", dataset_id, store)

    state_module.clear_active_dataset(store)

    assert state_module.active_sample_id(dataset_id, store) is None
    assert store[state_module.ACTIVE_SAMPLE] is None


def test_sample_keys_are_namespaced_and_reset_with_the_dataset() -> None:
    for key in (
        state_module.ACTIVE_SAMPLE,
        state_module.ASK_DRAFT,
        state_module.DEMO_RESULT,
        state_module.DATASET_EXPORT,
    ):
        assert key.startswith(state_module.STATE_PREFIX)
        assert key in state_module.DEFAULTS
        assert key in state_module.ACTIVE_DATASET_KEYS
    # The export selector is a widget key: clearing it with the dataset would
    # write to an already-instantiated widget.
    assert state_module.EXPORT_FORMAT in state_module.DEFAULTS
    assert state_module.EXPORT_FORMAT not in state_module.ACTIVE_DATASET_KEYS
    # Verified lineage spans dataset switches, so it is deliberately not
    # dataset-scoped; a full session reset still clears it.
    assert state_module.SAMPLE_LINEAGE in state_module.DEFAULTS
    assert state_module.SAMPLE_LINEAGE not in state_module.ACTIVE_DATASET_KEYS


def test_sample_lineage_survives_dataset_switch_and_resets_with_session() -> None:
    store: dict[str, Any] = {}
    state_module.initialize_state(store)
    source = "a" * 32
    derived = "b" * 32
    state_module.set_sample_lineage(source, "retail_sales", store)
    state_module.set_sample_lineage(derived, "retail_sales", store)

    state_module.set_active_dataset(derived, _metadata(derived), store)

    assert state_module.sample_id_for_lineage(source, store) == "retail_sales"
    assert state_module.sample_id_for_lineage(derived, store) == "retail_sales"

    state_module.clear_sample_lineage(derived, store)
    assert state_module.sample_id_for_lineage(derived, store) is None
    assert state_module.sample_id_for_lineage(source, store) == "retail_sales"

    state_module.reset_state(store)
    assert state_module.sample_id_for_lineage(source, store) is None


def test_sample_state_is_not_shared_between_plain_dicts() -> None:
    first: dict[str, Any] = {}
    second: dict[str, Any] = {}
    state_module.initialize_state(first)
    state_module.initialize_state(second)

    state_module.set_active_sample("retail_sales", "a" * 32, first)

    assert second[state_module.ACTIVE_SAMPLE] is None


def test_samples_are_not_loaded_until_tagged() -> None:
    assert samples_module.get_sample("retail_sales") is not None
    assert samples_module.get_sample(None) is None


# ---------------------------------------------------------------------------
# Native navigation links
# ---------------------------------------------------------------------------

_NAV_SCRIPT = """
import streamlit as st
from frontend import navigation

def home_page():
    st.title("Home")
    results = [
        navigation.page_link("prepare", label="Go to prepare", icon="🧹"),
        navigation.page_link("missing", label="Missing page"),
    ]
    st.write("results=" + repr(results))

def prepare_page():
    st.title("Prepare")

pages = {
    "home": st.Page(home_page, title="Home", url_path="home", default=True),
    "prepare": st.Page(prepare_page, title="Prepare", url_path="prepare"),
}
navigation.register_pages(pages)
st.navigation([pages["home"], pages["prepare"]]).run()
"""


def test_registered_pages_render_native_links_and_unknown_keys_are_ignored() -> None:
    app = AppTest.from_string(_NAV_SCRIPT).run()

    assert list(app.exception) == []
    links = app.get("page_link")
    assert len(links) == 1
    assert links[0].proto.label == "Go to prepare"
    assert links[0].proto.page == "prepare"
    assert any("results=[True, False]" in item.value for item in app.markdown)


def test_unregistered_page_links_render_nothing_without_raising() -> None:
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from frontend import navigation\n"
        "st.write('ok=' + str(navigation.page_link('prepare', label='Go')))\n"
    ).run()

    assert list(app.exception) == []
    assert len(app.get("page_link")) == 0
    assert any("ok=False" in item.value for item in app.markdown)


def test_application_builds_and_registers_every_navigation_page() -> None:
    script = (
        "import streamlit as st\n"
        "import frontend.streamlit_app as entry\n"
        "from frontend import navigation\n"
        "pages = entry._build_pages()\n"
        "navigation.register_pages(pages)\n"
        "st.write('keys=' + ','.join(sorted(pages)))\n"
        "st.write('titles=' + ','.join(pages[k].title for k in "
        "['home','dataset','explorer','prepare','insights','reports','analyst','history']))\n"
    )
    app = AppTest.from_string(script).run()

    assert list(app.exception) == []
    values = " ".join(item.value for item in app.markdown)
    assert "keys=analyst,dataset,explorer,history,home,insights,prepare,reports" in values
    assert (
        "titles=Home,Dataset,Explorer,Prepare,Insights,Reports,Analyst,History" in values
    )
    assert set(navigation.PAGE_KEYS) == {
        "home",
        "dataset",
        "explorer",
        "prepare",
        "insights",
        "reports",
        "analyst",
        "history",
    }
