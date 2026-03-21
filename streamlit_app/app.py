import streamlit as st


st.set_page_config(page_title="Estate Planner Chat", page_icon=":scroll:", layout="wide")

chat_page = st.Page("pages/1_chat.py", title="Chat", default=True)
knowledge_graph_page = st.Page("pages/2_knowledge_graph.py", title="Knowledge Graph")
documents_page = st.Page("pages/3_documents.py", title="Documents")

navigation = st.navigation([chat_page, knowledge_graph_page, documents_page])
navigation.run()
