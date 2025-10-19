from src.search import RAGSearch

def test_rag_pipeline():
    rag = RAGSearch()
    resp = rag.search_and_summarize("What are WHO HIV prevention guidelines?", top_k=2)
    assert resp is not None
    assert len(resp) > 10
