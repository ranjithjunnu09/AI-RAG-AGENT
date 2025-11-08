import streamlit as st
from main import run_agent
from streamlit_chat import message

st.set_page_config(page_title="🧠 RAG AI Agent", page_icon="🤖", layout="wide")

# 💅 Custom CSS
st.markdown("""
    <style>
    .main {
        background: linear-gradient(135deg, #141E30, #243B55);
        color: white;
    }
    .stTextInput>div>div>input {
        border-radius: 10px;
        background-color: #2e2e40;
        color: white;
        border: 1px solid #4B0082;
        padding: 10px;
    }
    .stButton>button {
        background: linear-gradient(90deg, #8A2BE2, #4B0082);
        color: white;
        border-radius: 10px;
        height: 45px;
        font-weight: bold;
        border: none;
        box-shadow: 0px 0px 5px #4B0082;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: scale(1.05);
    }
    .reflection-box {
        background-color: rgba(255,255,255,0.1);
        padding: 1rem;
        border-radius: 10px;
        margin-top: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ About the App")
st.sidebar.info("""
**LangGraph RAG Agent**

- 💡 Uses **Gemini API**
- 🧠 Powered by **LangChain + ChromaDB**
- 🔍 Retrieval-Augmented Generation
- 🔄 Reflection for relevance check
- ✨ Built by **Ranjith J**
""")
st.sidebar.markdown("🌟 *Ask anything from your knowledge base!*")

# Chat Section
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🤖 LangGraph RAG AI Agent")
st.caption("Ask your question — powered by RAG + Gemini")

query = st.chat_input("Type your question here...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})

    with st.spinner("Thinking..."):
        answer, reflection = run_agent(query)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.messages.append({"role": "reflection", "content": reflection})

# Display conversation
for i, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        message(msg["content"], is_user=True, key=f"user_{i}")
    elif msg["role"] == "assistant":
        message(msg["content"], key=f"ai_{i}")
    elif msg["role"] == "reflection":
        st.markdown(f"<div class='reflection-box'>🧩 <b>Reflection:</b><br>{msg['content']}</div>", unsafe_allow_html=True)
