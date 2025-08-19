import chromadb
from typing import List, Dict, Any, Optional
from ..config import rag_config

class VectorStore:
    def __init__(self):
        self.client: Optional[chromadb.PersistentClient] = None
        self.collection: Optional[chromadb.Collection] = None
        
    def initialize(self):
        """Initialize ChromaDB client and collection"""
        if not self.client:
            self.client = chromadb.PersistentClient(path=rag_config.vector_db_path)
            
        try:
            self.collection = self.client.create_collection("mental_health_knowledge")
        except:
            self.collection = self.client.get_collection("mental_health_knowledge")
    
    def add_documents(self, 
                     documents: List[str],
                     embeddings: List[List[float]], 
                     metadatas: List[Dict[str, Any]],
                     ids: List[str]):
        """Add documents to vector store"""
        if not self.collection:
            self.initialize()
            
        self.collection.add(
            embeddings=embeddings,
            documents=documents, 
            metadatas=metadatas,
            ids=ids
        )
    
    def search(self, 
              query_embedding: List[float], 
              k: int = None) -> Dict[str, Any]:
        """Search for similar documents"""
        if not self.collection:
            self.initialize()
            
        k = k or rag_config.retrieval_k
        
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )