from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.embedding import EmbeddingPipeline
from src.search import RAGSearch

# Example usage
if __name__ == "__main__":
    
    #load doc
    #docs = load_all_documents("data")   #only once
    store = FaissVectorStore("faiss_store")  #only once 
    
    #store.build_from_documents(docs) it create and store dont need to call again and again
    store.load()  #for inference vdatabase
    #print(store.query("How this digital adaptation kit was developed", top_k=3))
    
    
    
    rag_search = RAGSearch()
    query = "tell tell me WHO HIV prevention and testing strategies guidelines"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("Summary:", summary)
