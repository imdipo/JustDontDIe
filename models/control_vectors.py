import numpy as np
from typing import Dict, Optional
from repeng import ControlVector, ControlModel
from ..config import control_config

class ControlVectorManager:
    def __init__(self, model, layer_ids=None):
        self.vectors: Dict[str, ControlVector] = {}
        self.model = model
        self.layer_ids = layer_ids or list(range(-5, -18, -1))  # default layers
        self.control_model = ControlModel(self.model, self.layer_ids)
        
    def load_vectors(self):
        """Load all control vectors from GGUF files"""
        for personality, filename in control_config.available_personalities.items():
            vector_path = f"{control_config.vectors_path}{filename}"
            self.vectors[personality] = self._load_gguf_vector(vector_path)
    
    def _load_gguf_vector(self, path: str) -> ControlVector:
        """Load control vector from GGUF file using repeng"""
        try:
            # Ini cara load vector dari GGUF pakai repeng
            vector = ControlVector.import_gguf(path)
            return vector
        except Exception as e:
            print(f"Error loading vector from {path}: {e}")
            return None
    
    def get_vector(self, personality: str) -> Optional[ControlVector]:
        """Get control vector for specific personality"""
        return self.vectors.get(personality)
    
    def apply_vector(self, personality: str, strength: float = 1.0):
        """Apply control vector with given strength"""
        vector = self.get_vector(personality)
        if vector is not None:
            # Reset dulu control model
            self.control_model.reset()
            # Set vector dengan strength tertentu
            self.control_model.set_control(vector, strength)
            return True
        return False
    
    def apply_multiple_vectors(self, vector_configs: Dict[str, float]):
        """Apply multiple vectors with different strengths
        Args:
            vector_configs: dict seperti {"feminin": 0.7, "bahagia": -0.3, "sederhana": -0.7}
        """
        # Buat combined vector
        combined_vector = None
        
        for personality, strength in vector_configs.items():
            vector = self.get_vector(personality)
            if vector is not None:
                if combined_vector is None:
                    combined_vector = vector * strength
                else:
                    combined_vector = combined_vector + (vector * strength)
        
        if combined_vector is not None:
            self.control_model.reset()
            self.control_model.set_control(combined_vector)
            return True
        return False
    
    def reset_control(self):
        """Reset model ke state normal (tanpa control vector)"""
        self.control_model.reset()
    
    def generate_with_control(self, tokenizer, prompt: str, **generation_kwargs):
        """Generate text dengan control vector yang aktif"""
        inputs = tokenizer(prompt, return_tensors="pt")
        if hasattr(inputs, 'to'):
            inputs = inputs.to(self.model.device)
        
        with self.control_model:  # Context manager untuk apply control
            outputs = self.control_model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask if hasattr(inputs, 'attention_mask') else None,
                **generation_kwargs
            )
        
        return tokenizer.decode(outputs[0], skip_special_tokens=True)