import json
from typing import List, Dict, Any
from .preprocessing import process_scraped_data
from ..rag.embeddings import EmbeddingModel  
from ..rag.vector_store import VectorStore

class DataIngestion:
    def __init__(self):
        self.embedder = EmbeddingModel()
        self.vector_store = VectorStore()
        
    def ingest_json_file(self, file_path: str):
        """Ingest scraped data from JSON file"""
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            
        self.ingest_data(raw_data)
    
    def ingest_data(self, scraped_data: List[Dict[str, Any]]):
        """Ingest processed scraped data"""
        # Preprocess data
        processed_data = process_scraped_data(scraped_data)
        
        # Extract components for vector store
        documents = [item['text'] for item in processed_data]
        metadatas = [item['metadata'] for item in processed_data]  
        ids = [item['chunk_id'] for item in processed_data]
        
        # Generate embeddings
        embeddings = self.embedder.encode(documents)
        
        # Add to vector store
        self.vector_store.add_documents(
            documents=documents,
            embeddings=embeddings.tolist(),
            metadatas=metadatas,
            ids=ids
        )
        
        return f"Ingested {len(documents)} chunks from {len(scraped_data)} documents"