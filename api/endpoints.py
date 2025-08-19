import modal
from typing import Dict, Any
from ..rag_system import MentalHealthRAGSystem

# Modal app
app = modal.App("mental-health-chat")

# dependencies
image = modal.Image.debian_slim().pip_install([
    "llama-cpp-python[server]",
    "chromadb", 
    "sentence-transformers",
    "numpy",
    "fastapi",
    "pydantic"
])

# Volumes
model_volume = modal.Volume.from_name("mental-health-models", create_if_missing=True)

@app.function(
    image=image,
    gpu="T4",
    volumes={"/models": model_volume, "/data": model_volume},
    timeout=300,
    memory=8192
)
@modal.web_endpoint(method="POST")
def chat(request: Dict[str, Any]):
    """Main chat endpoint"""
    
    # Initialize RAG system (cached)
    if not hasattr(chat, "_rag_system"):
        chat._rag_system = MentalHealthRAGSystem()
        chat._rag_system.initialize()
    
    # Extract parameters
    message = request.get("message", "")
    personality = request.get("personality", "empathetic")
    max_tokens = request.get("max_tokens", 512)
    
    if not message:
        return {"error": "Message is required"}
    
    # Generate response
    try:
        result = chat._rag_system.chat(
            user_message=message,
            personality=personality, 
            max_tokens=max_tokens
        )
        return {"success": True, **result}
        
    except Exception as e:
        return {"error": f"Generation failed: {str(e)}"}

@app.function(
    image=image,
    volumes={"/data": model_volume},
    timeout=1800
)
def ingest_scraped_data(scraped_json: List[Dict[str, Any]]):
    """Endpoint to ingest scraped data"""
    from ..data.ingestion import DataIngestion
    
    try:
        ingestion = DataIngestion()
        result = ingestion.ingest_data(scraped_json)
        return {"success": True, "message": result}
        
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.function(
    image=image,
    volumes={"/data": model_volume}
)
def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "mental-health-rag"}