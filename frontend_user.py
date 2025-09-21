import streamlit as st
import uuid
import time
from backend_user import load_all_chats, save_all_chats, stream_chat_response

# -------------------------------
# 1. Page Config
# -------------------------------
st.set_page_config(page_title="Multi-User Chatbot", layout="wide")
st.title("🤖 Simple Multi-User Chatbot")

# -------------------------------
# 2. Get username
# -------------------------------
if "username" not in st.session_state:
    st.session_state.username = None

if not st.session_state.username:
    st.session_state.username = st.text_input("Enter your nickname to continue: Please enter only characters not numbers or special characters", key="username_input")

if not st.session_state.username:
    st.stop()  # wait until user enters nickname

username = st.session_state.username

# -------------------------------
# 3. Load chats for this user
# -------------------------------
if "all_chats" not in st.session_state:
    st.session_state.all_chats = load_all_chats(username)

if "current_chat_id" not in st.session_state:
    if st.session_state.all_chats:
        st.session_state.current_chat_id = list(st.session_state.all_chats.keys())[0]
    else:
        chat_id = str(uuid.uuid4())
        st.session_state.all_chats[chat_id] = {"title": "", "messages": []}
        st.session_state.current_chat_id = chat_id
        save_all_chats(username, st.session_state.all_chats)

# -------------------------------
# 4. Sidebar: Chat list
# -------------------------------
with st.sidebar:
    st.header(f"Chats for {username}")

    # Sort chats by recency
    sorted_chats = sorted(
        st.session_state.all_chats.items(),
        key=lambda x: x[1].get("last_updated", 0),
        reverse=True
    )

    # Show each chat as a button
    for cid, chat in sorted_chats:
        title = chat["title"] or f"Chat {list(st.session_state.all_chats.keys()).index(cid) + 1}"
        if st.button(title, key=f"chat_{cid}"):
            st.session_state.current_chat_id = cid

    st.markdown("---")
    if st.button("➕ New Chat"):
        chat_id = str(uuid.uuid4())
        st.session_state.all_chats[chat_id] = {
            "title": "",
            "messages": [],
            "last_updated": time.time()
        }
        st.session_state.current_chat_id = chat_id
        save_all_chats(username, st.session_state.all_chats)


# -------------------------------
# 5. Display conversation
# -------------------------------
current_chat = st.session_state.all_chats[st.session_state.current_chat_id]

for msg in current_chat["messages"]:
    if msg.type == "human":
        with st.chat_message("user"):
            st.write(msg.content)
    else:
        with st.chat_message("assistant"):
            st.write(msg.content)

# -------------------------------
# 6. Chat input
# -------------------------------
user_input = st.chat_input("Type your message...")
if user_input:
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        ai_message = st.write_stream(
            stream_chat_response(
                username,
                st.session_state.current_chat_id,
                st.session_state.all_chats,
                user_input,
            )
        )

