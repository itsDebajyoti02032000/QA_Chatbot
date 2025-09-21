import os
import json
from typing import Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.messages import messages_to_dict, messages_from_dict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
# -------------------------------
# 1. Load environment and initialize LLM
# -------------------------------
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY not set in .env")
# -------------------------------
# 2. LLM initialization
# -------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.7,
    api_key=API_KEY
)

# -------------------------------
# 2. Helpers
# -------------------------------
def get_user_file(username: str) -> str:
    """Return the JSON file path for a given username."""
    safe_name = username.replace(" ", "_")
    return f"chats_{safe_name}.json"

import time
def save_all_chats(username: str, all_chats: Dict[str, Any]):
    """Save all chats for a user to JSON file (serialize messages)."""
    file_path = get_user_file(username)
    # serializable_chats = {}
    # for cid, chat in all_chats.items():
    #     serializable_chats[cid] = {
    #         "title": chat["title"],
    #         "messages": messages_to_dict(chat["messages"]),  # ✅ convert
    #     }
    
    data = {}
    for chat_id, chat in all_chats.items():
        data[chat_id] = {
            "title": chat["title"],
            "messages": [{"type": m.type, "content": m.content} for m in chat["messages"]],
            "last_updated": chat.get("last_updated", time.time()),
        }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def load_all_chats(username: str) -> Dict[str, Any]:
    """Load all chats for a user from JSON file (deserialize messages)."""
    file_path = get_user_file(username)
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for chat_id in data:
                    data[chat_id]["messages"] = [
                        HumanMessage(content=m["content"]) if m["type"]=="human" else AIMessage(content=m["content"])
                        for m in data[chat_id]["messages"]
                    ]
            return data
        except :
            return {}
    else: 
        return {}


# -------------------------------
# 3. Streaming Chat Response
# -------------------------------
def stream_chat_response(username: str, chat_id: str, all_chats: Dict[str, Any], user_input: str):
    """
    Yields chunks of AI response as they are generated.
    """
    chat = all_chats[chat_id]

    # If it's the first message, set chat title
    if not chat["title"]:
        chat["title"] = user_input[:20]

    # Append user message
    chat["messages"].append(HumanMessage(content=user_input))

    partial_text = ""
    ai_msg: BaseMessage | None = None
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
            save_all_chats(username, all_chats)
