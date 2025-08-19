from typing import Dict, Any, List
from .models.base_model import MentalHealthLLM
from .models.control_vectors import ControlVectorManager
from .rag.retriever import RAGRetriever
from .config import api_config

class MentalHealthRAGSystem:
    def __init__(self):
        self.llm = MentalHealthLLM()
        self.control_vectors = ControlVectorManager()
        self.retriever = RAGRetriever()
        self._initialized = False
    
    def initialize(self):
        """Initialize all components"""
        if not self._initialized:
            self.llm.load_model()
            self.control_vectors.load_vectors()
            self._initialized = True
    
    def chat(self, 
             user_message: str, 
             personality: str = "empathetic",
             max_tokens: int = None) -> Dict[str, Any]:
        """Main chat interface"""
        if not self._initialized:
            self.initialize()
            
        max_tokens = max_tokens or api_config.max_tokens
        
        # Retrieve relevant context
        contexts = self.retriever.retrieve(user_message)
        context_text = self._format_context(contexts)
        
        # Apply control vector
        vector_applied = self.control_vectors.apply_vector(personality)
        
        # Build system prompt
        system_prompt = self._build_system_prompt()
        
        # Format full prompt
        full_prompt = self.llm.format_chat_prompt(
            system=system_prompt,
            user=user_message, 
            context=context_text
        )
        
        # Generate response
        response = self.llm.generate(
            full_prompt,
            max_tokens=max_tokens,
            temperature=api_config.temperature
        )
        
        return {
            "response": response,
            "personality": personality,
            "vector_applied": vector_applied,
            "contexts_used": len(contexts),
            "context_sources": [ctx['metadata'].get('source') for ctx in contexts[:3]]
        }
    
    def _format_context(self, contexts: List[Dict[str, Any]]) -> str:
        """Format retrieved contexts into string"""
        if not contexts:
            return ""
            
        context_parts = []
        for i, ctx in enumerate(contexts[:3]):  # Top 3 contexts
            source = ctx['metadata'].get('site', 'Unknown')
            content = ctx['content'][:300] + "..." if len(ctx['content']) > 300 else ctx['content']
            context_parts.append(f"[Sumber {i+1} - {source}]: {content}")
        
        return "\n\n".join(context_parts)
    
    def _build_system_prompt(self) -> str:
        """Build system prompt for mental health assistant"""
        return """Kamu adalah asisten kesehatan mental yang empati dan profesional untuk remaja Indonesia. 

PANDUAN:
- Berikan dukungan yang hangat dan tidak menghakimi
- Gunakan bahasa yang mudah dipahami remaja
- Jika ada konteks pengetahuan, gunakan informasi tersebut untuk memberikan saran yang akurat
- Selalu sarankan bantuan profesional untuk masalah serius
- Fokus pada solusi praktis dan coping strategies
- Hormati privasi dan jangan memaksa untuk berbagi detail pribadi

Berikan respons yang supportive dan konstruktif."""