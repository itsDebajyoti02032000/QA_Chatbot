# app.py
import os
import json
from dotenv import load_dotenv
import streamlit as st

# LangGraph / LangChain imports
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver

from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage

# -------------------------------
# 1. Define state type
# -------------------------------
class ChatState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# -------------------------------
# 2. LLM node
# -------------------------------
def agent_node(state: ChatState):
    """The node that calls the LLM with the history of messages."""
    resp = llm.invoke(state["messages"])
    return {"messages": [resp]}

# -------------------------------
# 3. Load environment variables
# -------------------------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")  # or GOOGLE_API_KEY

if not API_KEY:
    st.error("Please set the GEMINI_API_KEY environment variable in .env")
    st.stop()

# -------------------------------
# 4. Initialize LLM
# -------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.7,
    api_key=API_KEY
)

# -------------------------------
# 5. JSON memory persistence
# -------------------------------
MEMORY_FILE = "chat_memory.json"

def load_memory():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r") as f:
                messages_json = json.load(f)
            from langchain_core.messages import HumanMessage, AIMessage
            messages = []
            for msg in messages_json:
                if msg["type"] == "human":
                    messages.append(HumanMessage(content=msg["content"]))
                else:
                    messages.append(AIMessage(content=msg["content"]))
            return messages
        except:
            return []
    return []

def save_memory(messages):
    messages_json = [{"type": msg.type, "content": msg.content} for msg in messages]
    with open(MEMORY_FILE, "w") as f:
        json.dump(messages_json, f)

# -------------------------------
# 6. Build LangGraph with checkpoint memory
# -------------------------------
def get_graph():
    graph_builder = StateGraph(ChatState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.set_entry_point("agent")

    # Use InMemorySaver for checkpointing
    checkpointer = InMemorySaver()
    graph = graph_builder.compile(checkpointer=checkpointer)
    return graph, checkpointer

graph, checkpointer = get_graph()

# -------------------------------
# 7. Streamlit UI
# -------------------------------
st.set_page_config(page_title="LangGraph Gemini Chatbot", layout="centered")
st.title("Chatbot with LangGraph + Gemini + Persistent Memory")

# Initialize session state
if "history" not in st.session_state:
    st.session_state.history = load_memory()

# -------------------------------
# 8. Send message function
# -------------------------------
def send_message(user_input: str):
    from langchain_core.messages import HumanMessage

    # Append user message
    st.session_state.history.append(HumanMessage(content=user_input))

    # Invoke graph with a fixed thread_id for persistent memory
    result = graph.invoke(
        {"messages": st.session_state.history},
        {"configurable": {"thread_id": "user123"}}
    )

    # Get AI response
    ai_msg = result["messages"][-1]
    st.session_state.history.append(ai_msg)

    # Save updated memory to JSON
    save_memory(st.session_state.history)

    return ai_msg.content

# -------------------------------
# 9. Display chat messages
# -------------------------------
for msg in st.session_state.history:
    if msg.type == "human":
        with st.chat_message("user"):
            st.write(msg.content)
    else:
        with st.chat_message("assistant"):
            st.write(msg.content)

# -------------------------------
# 10. Chat input
# -------------------------------
user_input = st.chat_input("You: ")
if user_input:
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.write("Thinking...")
        try:
            response = send_message(user_input)
        except Exception as e:
            response = f"Error: {e}"
        placeholder.write(response)
