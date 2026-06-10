import streamlit as st
import os
from chatbot import (load_documents, chunk_documents,
                     build_vector_store, load_vector_store,
                     load_llm, answer_question)

st.set_page_config(page_title="Industrial Chatbot", page_icon="🤖")
st.title("🤖 AI Industrial Chatbot")
st.caption("Ask questions about your industrial documents")

@st.cache_resource
def setup():
    if not os.path.exists("faiss_index"):
        docs = load_documents()
        chunks = chunk_documents(docs)
        vs = build_vector_store(chunks)
    else:
        vs = load_vector_store()
    llm = load_llm()
    return vs, llm

with st.spinner("Loading knowledge base and model..."):
    vector_store, llm = setup()

st.success("Ready! Ask your question below.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if question := st.chat_input("Ask about your industrial documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer, sources = answer_question(question, vector_store, llm)
        st.write(answer)
        with st.expander("📄 Source chunks used"):
            for i, doc in enumerate(sources):
                st.write(f"**Chunk {i+1}:** {doc.page_content[:200]}...")

    st.session_state.messages.append({"role": "assistant", "content": answer})