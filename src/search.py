import os
from dotenv import load_dotenv
from src.vectorstore import FaissVectorStore
from langchain_groq import ChatGroq
from rank_bm25 import BM25Okapi
from typing import List, Dict
import numpy as np
import pickle

# Load environment variables
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")


class RAGSearch:
    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
        bm25_cache_path: str = "bm25_cache.pkl"
    ):
        # Initialize vectorstore
        self.vectorstore = FaissVectorStore(persist_dir, embedding_model)
        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")

        # Load or build vectorstore and BM25
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):
            from data_loader import load_all_documents
            docs = load_all_documents("data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()

        # Prepare BM25
        if os.path.exists(bm25_cache_path):
            with open(bm25_cache_path, "rb") as f:
                self.bm25, self.doc_texts = pickle.load(f)
        else:
            self.doc_texts = [m["text"] for m in self.vectorstore.metadata]
            tokenized_corpus = [text.split() for text in self.doc_texts]
            self.bm25 = BM25Okapi(tokenized_corpus)
            with open(bm25_cache_path, "wb") as f:
                pickle.dump((self.bm25, self.doc_texts), f)

        # Initialize LLM
        self.llm = ChatGroq(groq_api_key=api_key, model_name=llm_model)
        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def hybrid_search(self, query: str, top_k: int = 5, alpha: float = 0.6) -> List[Dict]:
        """
        Performs hybrid search combining semantic (FAISS) and lexical (BM25) retrieval.
        alpha controls the weighting:
        final_score = alpha * semantic_score + (1 - alpha) * bm25_score
        """
        # --- FAISS semantic search ---
        faiss_results = self.vectorstore.query(query, top_k=top_k * 2)

        # Helper: extract stable document ID
        def get_doc_id(meta: dict, idx: int):
            return meta.get("source") or meta.get("id") or meta.get("filename") or f"doc_{idx}"

        faiss_scores = {
            get_doc_id(r.get("metadata", {}), i): float(r.get("score", 0))
            for i, r in enumerate(faiss_results)
        }

        # --- BM25 lexical search ---
        tokenized_query = query.split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:top_k * 2]

        # --- Normalize scores safely ---
        bm25_min, bm25_max = np.min(bm25_scores), np.max(bm25_scores)
        bm25_range = bm25_max - bm25_min if bm25_max != bm25_min else 1
        bm25_norm = (bm25_scores - bm25_min) / (bm25_range + 1e-6)

        if faiss_scores:
            faiss_max = max(faiss_scores.values())
            faiss_norm = {k: (v / faiss_max if faiss_max > 0 else 0) for k, v in faiss_scores.items()}
        else:
            faiss_norm = {}

        # --- Combine scores ---
        combined = {}
        for idx in bm25_top_indices:
            meta = self.vectorstore.metadata[idx]
            src = get_doc_id(meta, idx)
            bm25_score = bm25_norm[idx]
            faiss_score = faiss_norm.get(src, 0.0)
            combined[src] = alpha * faiss_score + (1 - alpha) * bm25_score

        # --- Sort and select top_k ---
        ranked_sources = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for src, score in ranked_sources:
            doc_idx = self._find_doc_index_by_id(src)
            if doc_idx != -1:
                results.append({"metadata": self.vectorstore.metadata[doc_idx], "score": score})

        if not results:
            print("[WARN] No results found in hybrid search.")
        return results

    def _find_doc_index_by_id(self, doc_id: str) -> int:
        """Find document index by any available identifier."""
        for i, m in enumerate(self.vectorstore.metadata):
            if (
                m.get("source") == doc_id
                or m.get("id") == doc_id
                or m.get("filename") == doc_id
                or f"doc_{i}" == doc_id
            ):
                return i
        return -1


    def _find_doc_index_by_id(self, doc_id: str) -> int:
        """Find document index by any available identifier."""
        for i, m in enumerate(self.vectorstore.metadata):
            if (
                m.get("source") == doc_id
                or m.get("id") == doc_id
                or m.get("filename") == doc_id
                or f"doc_{i}" == doc_id
            ):
                return i
        return -1


    def _find_doc_index(self, source: str) -> int:
        for i, m in enumerate(self.vectorstore.metadata):
            if m["source"] == source:
                return i
        return -1

    def search_and_summarize(self, query: str, top_k: int = 5, alpha: float = 0.6) -> str:
        results = self.hybrid_search(query, top_k=top_k, alpha=alpha)
        texts = [r["metadata"].get("text", "") for r in results if r["metadata"]]
        context = "\n\n".join(texts)
        if not context:
            return "No relevant documents found."
        prompt = f"""Summarize the following context for the query: '{query}'\n\nContext:\n{context}\n\nSummary:"""
        response = self.llm.invoke([prompt])
        return response.content


# Example usage
if __name__ == "__main__":
    rag_search = RAGSearch()
    query = "tell tell me WHO HIV prevention and testing strategies guidelines"
    summary = rag_search.search_and_summarize(query, top_k=3, alpha=0.7)
    print("Summary:", summary)
