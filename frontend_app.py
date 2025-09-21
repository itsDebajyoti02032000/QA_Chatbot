# app.py
import streamlit as st
from backend import load_all_chats, save_all_chats, create_new_chat, stream_chat_response

# -------------------------------
# 1. Session state init
# -------------------------------
if "all_chats" not in st.session_state:
    st.session_state.all_chats = load_all_chats()

if not st.session_state.all_chats:
    st.session_state.current_chat_id = create_new_chat(st.session_state.all_chats)
else:
    if "current_chat_id" not in st.session_state or st.session_state.current_chat_id not in st.session_state.all_chats:
        st.session_state.current_chat_id = list(st.session_state.all_chats.keys())[0]

# -------------------------------
# 2. Sidebar: New chat + select
# -------------------------------
st.sidebar.title("Chats")
if st.sidebar.button("New Chat"):
    st.session_state.current_chat_id = create_new_chat(st.session_state.all_chats)

chat_options = list(st.session_state.all_chats.keys())
chat_titles = [
    st.session_state.all_chats[cid]["title"] if st.session_state.all_chats[cid]["title"] else f"Chat {i+1}"
    for i, cid in enumerate(chat_options)
]

if chat_options:
    selected_index = chat_options.index(st.session_state.current_chat_id)
    selected_index = st.sidebar.selectbox("Select Chat", range(len(chat_options)),
                                          format_func=lambda i: chat_titles[i],
                                          index=selected_index)
    st.session_state.current_chat_id = chat_options[selected_index]

current_chat = st.session_state.all_chats[st.session_state.current_chat_id]

# -------------------------------
# 3. Display chat messages
# -------------------------------
for msg in current_chat["messages"]:
    if msg.type == "human":
        with st.chat_message("user"):
            st.write(msg.content)
    else:
        with st.chat_message("assistant"):
            st.write(msg.content)

# -------------------------------
# 4. Chat input & streaming
# -------------------------------
user_input = st.chat_input("You: ")
if user_input:
    # Display user message
    with st.chat_message("user"):
        st.write(user_input)

    # Display AI response progressively
    with st.chat_message("assistant"):
        ai_message = st.write_stream(
            stream_chat_response(st.session_state.current_chat_id, st.session_state.all_chats, user_input)
        )

