import streamlit as st 
from rag import retrieve, recommend

st.set_page_config(page_title = "Movie recommender", page_icon = "🍿")
st.title("Movie recommender chatbot")


if "history" not in st.session_state:
    st.session_state.history = []


for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Describe what you want to watch today!"):
    st.session_state.history.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            reply = recommend(prompt, st.session_state.history[:-1])
        st.markdown(reply)

    st.session_state.history.append({"role": "assistant",
                                     "content": reply})