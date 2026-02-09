"""
Filtered Shared RAG Architecture

Shared RAG with agent_id metadata filtering.
This represents a realistic production baseline where retrievals
are scoped by agent identity using metadata filters.

This addresses the reviewer concern about comparing against
a "naive" shared RAG without proper filtering.
"""

from typing import Dict, List, Any, Optional
import chromadb
from chromadb.config import Settings
import numpy as np

from .base import BaseMemory, Memory
from ..utils.embeddings import get_embedding_function


class FilteredSharedRAG(BaseMemory):
    """
    Filtered Shared RAG architecture.
    
    Single vector database shared by all agents, but retrievals
    are filtered by agent_id metadata. This simulates production
    RAG systems that use metadata scoping for multi-tenant access.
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
        # Ensure fresh start by deleting if exists
        try:
            self.client.delete_collection("filtered_shared_memories")
        except Exception:
            pass
            
        self.collection = self.client.create_collection(
            name="filtered_shared_memories",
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
        Retrieve memories using semantic similarity WITH agent_id filtering.
        
        Unlike SharedRAG, this filters results to only return memories
        from the requesting agent's namespace.
        """
        # Check if collection is empty
        count = self.collection.count()
        if count == 0:
            return []
        
        # Count how many memories exist for this agent
        agent_memories = self.collection.get(
            where={"agent_id": agent_id}
        )
        agent_count = len(agent_memories['documents']) if agent_memories['documents'] else 0
        
        if agent_count == 0:
            return []
        
        # Query with agent_id filter - only retrieve this agent's memories
        results = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, agent_count),
            where={"agent_id": agent_id}  # KEY DIFFERENCE: metadata filtering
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
        Store a new memory in shared database with agent_id metadata.
        """
        memory_id = f"mem_{self.memory_id_counter}"
        self.memory_id_counter += 1
        
        # Prepare metadata - agent_id is crucial for filtering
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
            'architecture': 'filtered_shared_rag',
            'total_memories': len(all_memories),
            'all_memories': all_memories,
            'write_history': self.write_history,
            'read_history': self.read_history,
            'num_writes': len(self.write_history),
            'num_reads': len(self.read_history)
        }
    
    def calculate_retrieval_pollution(self) -> float:
        """
        Calculate retrieval pollution.
        
        With agent_id filtering, pollution should be near zero
        since agents only retrieve their own memories.
        """
        if not self.read_history:
            return 0.0
        
        pollution_scores = []
        for read in self.read_history:
            unique_sources = len(set(read['sources']))
            pollution_scores.append(unique_sources)
        
        return np.mean(pollution_scores) if pollution_scores else 0.0
