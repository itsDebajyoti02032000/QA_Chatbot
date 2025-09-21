# backend.py
import os
import json
import uuid
from dotenv import load_dotenv
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

# -------------------------------
# 1. Define state type
# -------------------------------
class ChatState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# -------------------------------
# 2. Load environment and initialize LLM
# -------------------------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not set in .env")

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.7,
    api_key=API_KEY
)

# -------------------------------
# 3. LangGraph & Checkpoint
# -------------------------------
def agent_node(state: ChatState):
    resp = llm.invoke(state["messages"])
    return {"messages": [resp]}

graph_builder = StateGraph(ChatState)
graph_builder.add_node("agent", agent_node)
graph_builder.set_entry_point("agent")
checkpointer = InMemorySaver()
graph = graph_builder.compile(checkpointer=checkpointer)

# -------------------------------
# 4. JSON memory
# -------------------------------
MEMORY_FILE = "multi_chat_memory.json"

def load_all_chats():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, "r") as f:
                data = json.load(f)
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
    data = {}
    for chat_id, chat in all_chats.items():
        data[chat_id] = {
            "title": chat["title"],
            "messages": [{"type": m.type, "content": m.content} for m in chat["messages"]]
        }
    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f)

# -------------------------------
# 5. Chat management
# -------------------------------
def create_new_chat(all_chats):
    chat_id = str(uuid.uuid4())
    all_chats[chat_id] = {"title": None, "messages": []}
    return chat_id

def stream_chat_response(chat_id, all_chats, user_input):
    chat = all_chats[chat_id]

    if not chat["title"]:
        chat["title"] = user_input[:50]

    chat["messages"].append(HumanMessage(content=user_input))

    partial_text = ""
    ai_msg = None
    try:
        for chunk in llm.stream(
            chat["messages"],
            config={"configurable": {"thread_id": chat_id}},
            stream_mode="messages"
        ):
            partial_text += chunk.content
            ai_msg = chunk
            yield partial_text
    finally:
        if ai_msg:
            chat["messages"].append(ai_msg)
            save_all_chats(all_chats)

