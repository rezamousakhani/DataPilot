"""Streamlit adapter for the DataPilot workspace."""

import streamlit as st

from datapilot import __version__

st.set_page_config(page_title="DataPilot", layout="wide")
st.title("DataPilot")
st.caption("Turn business data into clear decisions.")
st.write(f"Build {__version__}.")
st.info(
    "The API exposes dataset upload, profiling, and deterministic analysis. "
    "This workspace UI is not connected to it yet."
)
