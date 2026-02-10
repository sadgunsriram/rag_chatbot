from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain.llms import HuggingFacePipeline
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from transformers import pipeline

VECTOR_PATH = "vectorstore/faiss_index"


def get_rag_chain():
    # ✅ Embeddings (local, stable)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # ✅ Load FAISS vector store
    vectorstore = FAISS.load_local(
        VECTOR_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # ✅ Strict RAG prompt (no hallucination)
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a document-based AI assistant.
Answer ONLY using the context below.
If the answer is not present, say exactly:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""
    )

    # ✅ Local LLM (no API key)
    generator = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_length=256
    )

    llm = HuggingFacePipeline(pipeline=generator)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )

    return qa_chain
