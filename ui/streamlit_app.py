import streamlit as st
import os, sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.rag_chat import answer, MAX_MEMORY


st.title("🤖 DeepSeek Local RAG Chatbot")

if "chat" not in st.session_state:
    st.session_state.chat = []

q = st.text_input("Ask:")

if st.button("Send"):
    st.session_state.chat.append({"role":"user","content":q})
    resp = answer(q, st.session_state.chat)
    st.session_state.chat.append({"role":"bot","content":resp})

for msg in st.session_state.chat:
    st.write(f"**{msg['role']}**: {msg['content']}")

if st.button("Clear"):
    st.session_state.chat = []
    st.rerun()
