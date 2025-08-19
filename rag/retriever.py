from typing import List, Dict, Any
from .embeddings import EmbeddingModel
from .vector_store import VectorStore

class RAGRetriever:
    def __init__(self):
        self.embedder = EmbeddingModel()
        self.vector_store = VectorStore()
        
    def retrieve(self, query: str, k: int = None) -> List[Dict[str, Any]]:
        """Retrieve relevant documents for query"""
        # Encode query
        query_embedding = self.embedder.encode_single(query)
        
        # Search vector store
        results = self.vector_store.search(query_embedding.tolist(), k)
        
        # Format results
        contexts = []
        if results['documents']:
            for i, doc in enumerate(results['documents'][0]):
                contexts.append({
                    'content': doc,
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                })
        
        return contexts