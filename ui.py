import uuid
import streamlit as st
from langgraph.types import Command

from agent import agent

st.set_page_config(page_title="City Assistant", page_icon="🏙️", layout="centered")

st.markdown(
    """
    <style>
        .stApp { background-color: #0e1117; }
        .tool-badge {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            background: rgba(212, 175, 55, 0.15);
            color: #d4af37;
            border: 1px solid rgba(212, 175, 55, 0.35);
            font-size: 0.8rem;
            margin-bottom: 6px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Session state
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None

config = {"configurable": {"thread_id": st.session_state.thread_id}}

# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.header("🏙️ City Assistant")
    st.caption("LangChain + Mistral + Tavily")

    import os
    st.subheader("Environment")
    st.write("🌦️ OpenWeather key:", "✅" if os.getenv("OPENWEATHER_API_KEY") else "❌ missing")
    st.write("📰 Tavily key:", "✅" if os.getenv("TAVILY_API_KEY") else "❌ missing")
    st.write("🧠 Mistral key:", "✅" if os.getenv("MISTRAL_API_KEY") else "❌ missing")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.pending_interrupt = None
        st.rerun()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.title("🏙️ City Assistant")
st.caption("Ask about the weather or latest news for any city. Every tool call needs your approval first.")

# ---------------------------------------------------------
# Render chat history
# ---------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


def run_agent(payload):
    """Invoke the agent and either surface an approval request or the final reply."""
    result = agent.invoke(payload, config=config)
    interrupts = result.get("__interrupt__")

    if interrupts:
        st.session_state.pending_interrupt = interrupts[0]
    else:
        reply = result["messages"][-1].content
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.session_state.pending_interrupt = None

    st.rerun()


# ---------------------------------------------------------
# Pending tool-approval request
# ---------------------------------------------------------
if st.session_state.pending_interrupt:
    data = st.session_state.pending_interrupt.value

    with st.chat_message("assistant"):
        st.markdown('<span class="tool-badge">🔧 tool approval needed</span>', unsafe_allow_html=True)
        st.write(f"The agent wants to call **`{data['tool_name']}`** with arguments:")
        st.code(data["tool_args"])

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Approve", use_container_width=True, key="approve"):
                with st.spinner("Running tool..."):
                    run_agent(Command(resume={"approved": True}))
        with col2:
            if st.button("❌ Deny", use_container_width=True, key="deny"):
                with st.spinner("Skipping tool..."):
                    run_agent(Command(resume={"approved": False}))

# ---------------------------------------------------------
# Chat input (disabled while an approval is pending)
# ---------------------------------------------------------
else:
    user_input = st.chat_input("Ask about a city's weather or news...")
    if user_input:
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                run_agent({"messages": [{"role": "user", "content": user_input}]})