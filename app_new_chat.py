# app.py
import os
import json
import uuid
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
API_KEY = os.getenv("GEMINI_API_KEY")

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
# 5. JSON memory persistence for multiple chats
# -------------------------------
MEMORY_FILE = "multi_chat_memory.json"

def load_all_chats():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r") as f:
                data = json.load(f)
            # Convert messages to BaseMessage objects
            from langchain_core.messages import HumanMessage, AIMessage
            for chat_id in data:
                data[chat_id]["messages"] = [
                    HumanMessage(content=m["content"]) if m["type"]=="human" else AIMessage(content=m["content"])
                    for m in data[chat_id]["messages"]
                ]
            return data
        except:
            return {}
    return {}

def save_all_chats(all_chats):
    # Convert messages to JSON-serializable
    data = {}
    for chat_id, chat in all_chats.items():
        data[chat_id] = {
            "title": chat["title"],
            "messages": [{"type": m.type, "content": m.content} for m in chat["messages"]]
        }
    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f)

# -------------------------------
# 6. Build LangGraph with checkpoint memory
# -------------------------------
def get_graph():
    graph_builder = StateGraph(ChatState)
    graph_builder.add_node("agent", agent_node)
    graph_builder.set_entry_point("agent")

    checkpointer = InMemorySaver()
    graph = graph_builder.compile(checkpointer=checkpointer)
    return graph, checkpointer

graph, checkpointer = get_graph()

# -------------------------------
# 7. Streamlit UI: Sidebar for chats
# -------------------------------
st.set_page_config(page_title="Multi-Chat LangGraph Bot", layout="wide")
st.title("LangGraph Gemini Chatbot (Multi-Chat)")

# Initialize session state
if "all_chats" not in st.session_state:
    st.session_state.all_chats = load_all_chats()

# Ensure there is at least one chat
if not st.session_state.all_chats:
    chat_id = str(uuid.uuid4())
    st.session_state.all_chats[chat_id] = {"title": None, "messages": []}
    st.session_state.current_chat_id = chat_id
else:
    # If current_chat_id is None or invalid, pick the first chat
    if "current_chat_id" not in st.session_state or st.session_state.current_chat_id not in st.session_state.all_chats:
        st.session_state.current_chat_id = list(st.session_state.all_chats.keys())[0]


# if "current_chat_id" not in st.session_state:
#     st.session_state.current_chat_id = None

# Sidebar: New Chat + select old chat
st.sidebar.title("Chats")
if st.sidebar.button("New Chat"):
    chat_id = str(uuid.uuid4())
    st.session_state.current_chat_id = chat_id
    st.session_state.all_chats[chat_id] = {"title": None, "messages": []}

# Display human-readable chat titles in sidebar
chat_options = list(st.session_state.all_chats.keys())
chat_titles = [
    st.session_state.all_chats[cid]["title"] if st.session_state.all_chats[cid]["title"] else f"Chat {i+1}"
    for i, cid in enumerate(chat_options)
]

if chat_options:
    selected_index = chat_options.index(st.session_state.current_chat_id) if st.session_state.current_chat_id in chat_options else 0
    selected_index = st.sidebar.selectbox("Select Chat", range(len(chat_options)), format_func=lambda i: chat_titles[i], index=selected_index)
    st.session_state.current_chat_id = chat_options[selected_index]

# Load current chat history
current_chat = st.session_state.all_chats[st.session_state.current_chat_id]
current_history = current_chat["messages"]

# -------------------------------
# 8. Send message function
# -------------------------------
def send_message(user_input: str):
    from langchain_core.messages import HumanMessage

    # Set first message as chat title if title not set
    if not current_chat["title"]:
        current_chat["title"] = user_input[:50]  # truncate if too long

    # Append user message
    current_history.append(HumanMessage(content=user_input))

    # Invoke graph with unique thread_id per chat
    result = graph.invoke(
        {"messages": current_history},
        {"configurable": {"thread_id": st.session_state.current_chat_id}}
    )

    # Get AI response
    ai_msg = result["messages"][-1]
    current_history.append(ai_msg)

    # Save updated memory
    save_all_chats(st.session_state.all_chats)

    return ai_msg.content

# -------------------------------
# 9. Display chat messages
# -------------------------------
for msg in current_history:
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
