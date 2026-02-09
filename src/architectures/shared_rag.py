"""
Shared RAG Architecture

All agents read and write to a single vector database.
Uses sentence-transformers for local (free) embeddings.
"""

from typing import Dict, List, Any, Optional
import chromadb
from chromadb.config import Settings
import numpy as np

from .base import BaseMemory, Memory
from ..utils.embeddings import get_embedding_function


class SharedRAG(BaseMemory):
    """
    Shared RAG architecture.
    
    Single vector database shared by all agents.
    Uses local embeddings (sentence-transformers) by default.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Initialize ChromaDB
        self.client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            allow_reset=True
        ))
        
        # Get embedding function (defaults to local/free)
        embedding_provider = config.get('embedding_provider', 'local')
        embedding_fn = get_embedding_function(embedding_provider)
        
        # Create single collection for all agents
        # Create single collection for all agents
        # Ensure fresh start by deleting if exists
        try:
            self.client.delete_collection("shared_memories")
        except Exception:
            pass
            
        self.collection = self.client.create_collection(
            name="shared_memories",
            metadata={"hnsw:space": "cosine"},
            embedding_function=embedding_fn
        )
        
        self.memory_id_counter = 0
    
    def read(
        self, 
        query: str, 
        agent_id: str, 
        top_k: int = 5
    ) -> List[Memory]:
        """
        Retrieve memories using semantic similarity.
        
        All memories in the shared database are searchable.
        """
        # Check if collection is empty
        count = self.collection.count()
        if count == 0:
            return []
            
        # Query the collection
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, count)
        )
        
        # Convert to Memory objects
        memories = []
        if results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                metadata = results['metadatas'][0][i]
                memories.append(Memory(
                    content=doc,
                    agent_id=metadata['agent_id'],
                    timestamp=metadata['timestamp'],
                    domain=metadata.get('domain'),
                    metadata=metadata
                ))
        
        # Log the read
        self._log_read(agent_id, query, memories)
        
        return memories
    
    def write(
        self, 
        content: str, 
        agent_id: str,
        domain: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Store a new memory in shared database.
        """
        memory_id = f"mem_{self.memory_id_counter}"
        self.memory_id_counter += 1
        
        # Prepare metadata
        meta = {
            'agent_id': agent_id,
            'timestamp': self.turn_counter,
            'domain': domain or 'unknown',
            **(metadata or {})
        }
        
        # Add to collection
        self.collection.add(
            documents=[content],
            metadatas=[meta],
            ids=[memory_id]
        )
        
        # Log the write
        self._log_write(agent_id, content, domain)
        
        return True
    
    def get_state(self) -> Dict[str, Any]:
        """Get current memory state"""
        # Retrieve all memories
        all_data = self.collection.get()
        
        all_memories = []
        if all_data['documents']:
            for i, doc in enumerate(all_data['documents']):
                meta = all_data['metadatas'][i]
                all_memories.append({
                    'content': doc,
                    'agent_id': meta['agent_id'],
                    'timestamp': meta['timestamp'],
                    'domain': meta.get('domain')
                })
        
        return {
            'architecture': 'shared_rag',
            'total_memories': len(all_memories),
            'all_memories': all_memories,
            'write_history': self.write_history,
            'read_history': self.read_history,
            'num_writes': len(self.write_history),
            'num_reads': len(self.read_history)
        }
    
    def calculate_retrieval_pollution(self) -> float:
        """
        Calculate retrieval pollution: how often relevant memories are buried.
        
        Returns:
            Average number of irrelevant memories retrieved per query
        """
        if not self.read_history:
            return 0.0
        
        # This is a simplified metric - in practice, you'd need ground truth
        # For now, count reads where agent retrieved from many different sources
        pollution_scores = []
        for read in self.read_history:
            unique_sources = len(set(read['sources']))
            pollution_scores.append(unique_sources)
        
        return np.mean(pollution_scores) if pollution_scores else 0.0