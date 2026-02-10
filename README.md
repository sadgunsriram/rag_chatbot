# Mini RAG Chatbot

## Objective
Build a Retrieval-Augmented Generation (RAG) chatbot that answers questions strictly from uploaded documents.

## Tech Stack
- Python
- Streamlit
- LangChain
- OpenAI Embeddings
- FAISS Vector Database

## Chunking Strategy
- Chunk Size: 500 characters
- Overlap: 100 characters
Ensures semantic continuity across chunks.

## Embeddings
OpenAI embeddings are used to convert text chunks into vectors for semantic search.

## Retrieval Logic
- FAISS performs similarity search
- Top-3 relevant chunks are retrieved
- Passed to the LLM as context

## Prompt Design
The prompt strictly instructs the LLM to answer only from retrieved context.
If information is missing, it responds with:
"I don’t know based on the provided documents."

## Failure Case
Question outside document scope:
"What is the capital of France?"

Expected Output:
"I don’t know based on the provided documents."

## How to Run
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python ingest.py
streamlit run app.py
