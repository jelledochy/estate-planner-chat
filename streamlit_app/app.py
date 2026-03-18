import streamlit as st


st.set_page_config(page_title="Estate Planner Chat", page_icon=":scroll:", layout="wide")

st.title("Estate Planner Chat")
st.write("Streamlit UI for the Estate Planner project.")
st.info(
    "Start the backend in the devcontainer with:\n"
    "`poetry run uvicorn app.main:app --host 0.0.0.0 --port 8000`"
)
st.write("Use the pages in the sidebar for chat, graph, and document views.")
