import streamlit as st
import os

st.set_page_config(page_title="Mini RAG Chatbot", layout="wide")

st.title("📄 Mini RAG Chatbot (Gemini)")
st.write("Upload documents and ask questions strictly from them.")

uploaded_files = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if uploaded_files:
    os.makedirs("data/uploads", exist_ok=True)
    for file in uploaded_files:
        with open(f"data/uploads/{file.name}", "wb") as f:
            f.write(file.read())
    st.success("Files uploaded successfully!")

if st.button("Create Knowledge Base"):
    try:
        from ingest import create_vector_store
        create_vector_store()
        st.success("Vector database created!")
    except Exception as e:
        st.error("Vector DB creation failed")
        st.exception(e)

query = st.text_input("Ask a question")

if query:
    try:
        from rag_chain import get_rag_chain
        rag_chain = get_rag_chain()
        response = rag_chain(query)

        st.subheader("Answer")
        st.write(response["result"])

        st.subheader("Source Chunks")
        for doc in response["source_documents"]:
            st.info(doc.page_content)
    except Exception as e:
        st.error("Answer generation failed")
        st.exception(e)
