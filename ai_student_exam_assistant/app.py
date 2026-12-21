import streamlit as st
from src.rag_pipeline import build_vector_store, answer_question

st.set_page_config(page_title="AI Student Exam Assistant", page_icon="🎓", layout="wide")

st.title("🎓 AI Student Exam Assistant")
st.caption("Upload your study PDFs and ask questions. Answers are grounded in your uploaded material.")

with st.sidebar:
    st.header("1. Upload study material")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple lecture notes, textbooks, or study guides.",
    )
    groq_api_key = st.text_input(
        "Groq API key",
        type="password",
        help="Your key is used only for this app session. You can also set GROQ_API_KEY in your environment.",
    )
    build_button = st.button("Process documents", type="primary", use_container_width=True)
    st.divider()
    st.caption("Processing uses local PDF extraction, embeddings, and FAISS. Groq is used to generate answers.")

if build_button:
    if not uploaded_files:
        st.warning("Upload at least one PDF before processing.")
    else:
        with st.spinner("Reading PDFs, creating chunks, and building the search index..."):
            try:
                st.session_state.vector_store = build_vector_store(uploaded_files)
                st.session_state.processed_files = [f.name for f in uploaded_files]
                st.session_state.groq_api_key = groq_api_key.strip()
                st.session_state.messages = []
                st.success(f"Processed {len(uploaded_files)} PDF file(s). You can ask questions now.")
            except Exception as exc:
                st.error(f"Could not process the documents: {exc}")

if "vector_store" not in st.session_state:
    st.info("Start by uploading one or more PDFs in the sidebar and selecting **Process documents**.")
else:
    st.success("Indexed: " + ", ".join(st.session_state.get("processed_files", [])))

    for message in st.session_state.get("messages", []):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("Sources used"):
                    for source in message["sources"]:
                        st.write(source)

    question = st.chat_input("Ask a question about your study material...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        api_key = st.session_state.get("groq_api_key") or groq_api_key.strip()
        with st.chat_message("assistant"):
            with st.spinner("Searching your documents and preparing an answer..."):
                try:
                    result = answer_question(
                        vector_store=st.session_state.vector_store,
                        question=question,
                        groq_api_key=api_key or None,
                    )
                    st.markdown(result["answer"])
                    if result["sources"]:
                        with st.expander("Sources used"):
                            for source in result["sources"]:
                                st.write(source)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    })
                except Exception as exc:
                    st.error(f"Something went wrong: {exc}")

st.divider()
st.caption("Tip: Ask focused questions such as “Explain the working principle of a PN junction diode.”")
