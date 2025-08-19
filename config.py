from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class ModelConfig:
    model_path: str = "/models/OpenMia-Indo-Mistral-7b-v4.Q4_K_M.gguf"
    context_length: int = 4096
    gpu_layers: int = -1
    
@dataclass
class ControlVectorConfig:
    vectors_path: str = "/models"
    available_personalities: Dict[str, str] = None
    
    def __post_init__(self):
        if self.available_personalities is None:
            self.available_personalities = {
                "empathetic": "bahagia.gguf",
                "supportive": "sederhana.gguf", 
                "gentle": "feminin.gguf",
                "balanced": "cumulative.gguf"
            }

@dataclass 
class RAGConfig:
    embedding_model: str = "all-MiniLM-L6-v2"
    vector_db_path: str = "/data/chroma"
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_k: int = 5

@dataclass
class APIConfig:
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.95

# Global configs
model_config = ModelConfig()
control_config = ControlVectorConfig()  
rag_config = RAGConfig()
api_config = APIConfig()