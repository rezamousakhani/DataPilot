"""Streamlit adapter for the DataPilot workspace."""

import streamlit as st

from datapilot import __version__

st.set_page_config(page_title="DataPilot", layout="wide")
st.title("DataPilot")
st.caption("Turn business data into clear decisions.")
st.write(f"Foundation build {__version__}.")
st.info("Dataset upload and analysis are not available in this version.")
