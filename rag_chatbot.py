import streamlit as st
import os
from pages.backend import rag_functions

st.set_page_config(page_title="RAG Chatbot", page_icon="💬", layout="wide")
st.title("RAG Chatbot")

# -------- Session init --------
if "conversation" not in st.session_state:
    st.session_state.conversation = None
if "history" not in st.session_state:
    st.session_state.history = []
if "source" not in st.session_state:
    st.session_state.source = []

# -------- Setting form --------
with st.expander("Setting the LLM", expanded=True):
    st.markdown("This page is used to have a chat with the uploaded documents")
    with st.form("setting"):
        c1, c2, c3 = st.columns(3)
        with c1:
            token = st.text_input("Hugging Face Token (not used for local)", type="password")
        with c2:
            llm_model = st.text_input("LLM model", value="Qwen/Qwen2.5-1.5B-Instruct")
        with c3:
            instruct_embeddings = st.text_input("Instruct Embeddings", value="hkunlp/instructor-xl")

        c4, c5, c6 = st.columns(3)
        with c4:
            os.makedirs("vector store", exist_ok=True)
            vs_list = os.listdir("vector store")
            if not vs_list:
                st.warning("No vector store found. Go to 'Document embedding' page to create one.")
            default_idx = vs_list.index("naruto_snake") if "naruto_snake" in vs_list else 0 if vs_list else 0
            vector_store = st.selectbox("Vector Store", vs_list if vs_list else ["(empty)"], index=default_idx if vs_list else 0)
        with c5:
            temperature = st.number_input("Temperature", value=1.0, step=0.1)
        with c6:
            max_length = st.number_input("Maximum character length", value=128, step=1, min_value=16, max_value=2048)

        create_chatbot = st.form_submit_button("Create chatbot")

# -------- Create chatbot when button pressed (local LLM) --------
if create_chatbot:
    if not os.path.exists(os.path.join("vector store", vector_store)):
        st.error("Vector store not found. Please create it in the 'Document embedding' page.")
    else:
        try:
            st.session_state.conversation = rag_functions.prepare_rag_llm(
                token_unused=None,                        # ไม่ใช้แล้วสำหรับ local
                llm_model=llm_model,
                instruct_embeddings=instruct_embeddings,
                vector_store_name=vector_store,
                temperature=temperature,
                max_length=max_length,
            )
            st.success("Chatbot is ready! You can start asking questions below.")
        except Exception as e:
            st.error(f"Failed to create chatbot: {e}")


# -------- Show chat history --------
# แสดงเฉพาะฝั่ง UI ด้วย dict, backend ใช้ tuple
for msg in st.session_state.history:
    if isinstance(msg, dict) and "role" in msg and "content" in msg:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

# -------- Chat input --------

question = st.chat_input("Ask a question")
if question:
    # show user message (UI)
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # generate answer (ฟังก์ชันจะเตือนเองถ้ายังไม่ได้ create)
    answer, src = rag_functions.generate_answer(question, _token_unused:=None)
    with st.chat_message("assistant"):
        st.write(answer)

    st.session_state.history.append({"role": "assistant", "content": answer})
    st.session_state.source.append({"question": question, "answer": answer, "document": src})

    # sync history สำหรับ backend (list of tuple)
    backend_history = []
    for msg in st.session_state.history:
        if isinstance(msg, dict) and msg.get("role") == "user":
            backend_history.append(("Human", msg.get("content", "")))
        elif isinstance(msg, dict) and msg.get("role") == "assistant":
            backend_history.append(("AI", msg.get("content", "")))
    st.session_state.history = backend_history

# -------- Sources --------
with st.expander("Source documents"):
    st.write(st.session_state.source)
