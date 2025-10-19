# backend/app_main.py
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import os

# Import your project modules
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

# LangChain imports for automatic LangSmith tracing
from langchain.chat_models import ChatOpenAI
from langchain.chains import RetrievalQA

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------
# Load FAISS vector store
# -------------------------------
FAISS_PATH = os.environ.get("FAISS_PATH", "faiss_store")
store = FaissVectorStore(FAISS_PATH)
try:
    store.load()
except Exception as e:
    print("Warning: failed to load faiss store:", e)

# -------------------------------
# Setup RAG with LangChain for automatic LangSmith tracing
# -------------------------------
try:
    rag_search = RAGSearch(vectorstore=store)
except TypeError:
    rag_search = RAGSearch()

# If your FaissVectorStore has a LangChain retriever method:
retriever = getattr(store, "as_langchain_retriever", lambda top_k=3: None)(top_k=3)

# Wrap RAG in a LangChain RetrievalQA chain for tracing
if retriever:
    llm = ChatOpenAI(model_name="gpt-4", temperature=0)  # auto-traced if LANGSMITH_TRACING=true
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)
else:
    qa_chain = None  # fallback if retriever method not implemented

# -------------------------------
# Request model
# -------------------------------
class QueryIn(BaseModel):
    query: str
    top_k: int = 3

# -------------------------------
# Home endpoint
# -------------------------------
@app.get("/")
async def home():
    return {
        "message": "Welcome to the FastAPI RAG Backend!",
        "status": "running",
        "port": int(os.environ.get("PORT", 8000))
    }

# -------------------------------
# RAG query endpoint
# -------------------------------
@app.post("/api/query")
async def query_endpoint(payload: QueryIn):
    # Use LangChain RetrievalQA chain if available (traces automatically to LangSmith)
    if qa_chain:
        result = qa_chain({"query": payload.query})
        summary = result["result"]
        sources = [d.metadata for d in result["source_documents"]]
    else:
        # fallback to your original RAGSearch
        summary = rag_search.search_and_summarize(payload.query, top_k=payload.top_k)
        sources = []

    return {"summary": summary, "sources": sources}

# -------------------------------
# Run Uvicorn
# -------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
