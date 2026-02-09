"""
Embedding utilities for RAG architectures.

Supports multiple embedding providers:
- sentence-transformers (local, free - recommended)
- Google text-embedding-004 (requires API key)
"""

import os
from typing import List, Optional
from chromadb import EmbeddingFunction, Documents, Embeddings


class LocalEmbeddingFunction(EmbeddingFunction[Documents]):
    """
    Local embedding function using sentence-transformers.
    
    Runs entirely on your machine - no API calls, completely free.
    
    Recommended models:
    - all-MiniLM-L6-v2: Fast, 384 dimensions (default)
    - all-mpnet-base-v2: Better quality, 768 dimensions
    - multi-qa-MiniLM-L6-cos-v1: Optimized for Q&A retrieval
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize local embedding function.
        
        Args:
            model_name: sentence-transformers model name
        """
        from sentence_transformers import SentenceTransformer
        
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def __call__(self, input: Documents) -> Embeddings:
        """
        Generate embeddings for a list of documents.
        
        Args:
            input: List of text documents
            
        Returns:
            List of embedding vectors
        """
        embeddings = self.model.encode(input, convert_to_numpy=True)
        return embeddings.tolist()


class GoogleEmbeddingFunction(EmbeddingFunction[Documents]):
    """
    ChromaDB embedding function using Google's text-embedding-004.
    
    Requires GOOGLE_API_KEY environment variable.
    Good quality but has API costs.
    """
    
    def __init__(self, api_key: str = None, model_name: str = "text-embedding-004"):
        """
        Initialize the embedding function.
        
        Args:
            api_key: Google API key. Uses GOOGLE_API_KEY env var if not provided.
            model_name: Embedding model name.
        """
        import google.generativeai as genai
        
        api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "No API key provided. Set GOOGLE_API_KEY environment variable."
            )
        genai.configure(api_key=api_key)
        self.genai = genai
        self.model_name = f"models/{model_name}"
    
    def __call__(self, input: Documents) -> Embeddings:
        """Generate embeddings for a list of documents."""
        embeddings = []
        
        for text in input:
            result = self.genai.embed_content(
                model=self.model_name,
                content=text,
                task_type="retrieval_document"
            )
            embeddings.append(result['embedding'])
        
        return embeddings


# Global cache for embedding functions (avoids reloading model each experiment)
_embedding_cache = {}


def get_embedding_function(
    provider: str = "local",
    model_name: Optional[str] = None
) -> EmbeddingFunction:
    """
    Get embedding function by provider (cached to avoid reloading).
    
    Args:
        provider: "local" (free) or "google" (API required)
        model_name: Optional model name override
        
    Returns:
        Embedding function for ChromaDB
    """
    # Use default model names if not specified
    if provider == "local":
        model_name = model_name or "all-MiniLM-L6-v2"
    elif provider == "google":
        model_name = model_name or "text-embedding-004"
    
    # Check cache first
    cache_key = f"{provider}:{model_name}"
    if cache_key in _embedding_cache:
        return _embedding_cache[cache_key]
    
    # Create new embedding function
    if provider == "local":
        embedding_fn = LocalEmbeddingFunction(model_name)
    elif provider == "google":
        embedding_fn = GoogleEmbeddingFunction(model_name=model_name)
    else:
        raise ValueError(f"Unknown embedding provider: {provider}")
    
    # Cache and return
    _embedding_cache[cache_key] = embedding_fn
    return embedding_fn


def embed_texts_local(texts: List[str], model_name: str = "all-MiniLM-L6-v2") -> List[List[float]]:
    """
    Convenience function to embed texts locally.
    
    Args:
        texts: List of texts to embed
        model_name: sentence-transformers model
        
    Returns:
        List of embedding vectors
    """
    from sentence_transformers import SentenceTransformer
    
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, convert_to_numpy=True)
    return embeddings.tolist()
