from sentence_transformers import SentenceTransformer
from typing import List, Optional
import numpy as np
from ..config import rag_config

class EmbeddingModel:
    def __init__(self):
        self.model: Optional[SentenceTransformer] = None
        
    def load_model(self):
        """Load sentence transformer model"""
        if not self.model:
            self.model = SentenceTransformer(rag_config.embedding_model)
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts to embeddings"""
        if not self.model:
            self.load_model()
        return self.model.encode(texts)
    
    def encode_single(self, text: str) -> np.ndarray:
        """Encode single text to embedding"""
        return self.encode([text])[0]