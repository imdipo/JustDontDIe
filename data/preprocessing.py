from typing import List, Dict, Any
from ..config import rag_config

def chunk_text(text: str, 
               chunk_size: int = None, 
               overlap: int = None) -> List[str]:
    """Split text into overlapping chunks"""
    chunk_size = chunk_size or rag_config.chunk_size
    overlap = overlap or rag_config.chunk_overlap
    
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk_words = words[i:i + chunk_size]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        
        if i + chunk_size >= len(words):
            break
    
    return chunks

def process_scraped_data(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Process scraped JSON data for ingestion"""
    processed = []
    
    for item in data:
        # Handle missing title
        title = item.get('title', 'No title')
        if title == 'No title' and item.get('content'):
            # Try to extract title from first line of content
            first_line = item['content'].split('\n')[0][:100]
            title = first_line if len(first_line) > 10 else 'No title'
        
        # Combine title and content
        full_text = f"{title}\n\n{item.get('content', '')}"
        
        # Chunk the text
        chunks = chunk_text(full_text)
        
        # Create processed entries for each chunk
        for idx, chunk in enumerate(chunks):
            processed.append({
                'text': chunk,
                'metadata': {
                    'source': item.get('source', ''),
                    'site': item.get('site', ''),
                    'word_count': item.get('word_count', 0),
                    'original_title': item.get('title', 'No title'),
                    'chunk_index': idx,
                    'total_chunks': len(chunks)
                },
                'chunk_id': f"{item.get('site', 'unknown')}_{hash(item.get('source', ''))}_{idx}"
            })
    
    return processed