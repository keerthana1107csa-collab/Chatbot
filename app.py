"""Simple chat UI. Run with: streamlit run app.py"""
import streamlit as st
from chatbot import FAQChatbot

st.set_page_config(page_title="FAQ Chatbot", page_icon="💬")
st.title("💬 FAQ Chatbot")
st.caption("Ask me about orders, shipping, returns, payments and more.")


@st.cache_resource
def load_bot():
    return FAQChatbot()


bot = load_bot()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! How can I help you today?"}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("Type your question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    answer, matched, score = bot.get_response(prompt)
    with st.chat_message("assistant"):
        st.write(answer)
        if matched:
            st.caption(f"Matched FAQ: {matched} (similarity {score:.2f})")
    st.session_state.messages.append({"role": "assistant", "content": answer})
