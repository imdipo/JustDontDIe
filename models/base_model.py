from llama_cpp import Llama
from typing import Optional, Dict, Any
import numpy as np
from ..config import model_config

class MentalHealthLLM:
    def __init__(self):
        self.model: Optional[Llama] = None
        
    def load_model(self):
        """Load the base LLM model"""
        if not self.model:
            self.model = Llama(
                model_path=model_config.model_path,
                n_ctx=model_config.context_length,
                n_gpu_layers=model_config.gpu_layers,
                verbose=False
            )
            
    def generate(self, 
                prompt: str,
                max_tokens: int = 512,
                temperature: float = 0.7,
                **kwargs) -> str:
        """Generate text response"""
        if not self.model:
            self.load_model()
            
        response = self.model(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=["<|im_end|>", "<|im_start|>"],
            **kwargs
        )
        
        return response["choices"][0]["text"].strip()
    
    def format_chat_prompt(self, system: str, user: str, context: str = "") -> str:
        """Format prompt with chat template"""
        system_with_context = f"{system}\n\nKONTEKS:\n{context}" if context else system
        
        return f"""<|im_start|>system
{system_with_context}<|im_end|>
<|im_start|>user
{user}<|im_end|>
<|im_start|>assistant
"""