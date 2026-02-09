"""
Namespaced RAG Architecture

Each agent has its own vector database (namespace).
Agents can read from other namespaces, but this is tracked.
Uses sentence-transformers for local (free) embeddings.
"""

from typing import Dict, List, Any, Optional
import chromadb
from chromadb.config import Settings

from .base import BaseMemory, Memory
from ..utils.embeddings import get_embedding_function


class NamespacedRAG(BaseMemory):
    """
    Namespaced RAG architecture.
    
    Each agent has a separate vector database.
    Agents can read from others' namespaces (tracked for contamination).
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
        self.embedding_fn = get_embedding_function(embedding_provider)
        
        # Per-agent collections
        self.collections = {}  # agent_id -> collection
        
        self.memory_id_counter = 0
        self.cross_namespace_reads = []  # Track cross-namespace accesses
    
    def _get_or_create_collection(self, agent_id: str):
        """Get or create collection for an agent"""
        if agent_id not in self.collections:
            collection_name = f"agent_{agent_id}_memories"
            # Ensure fresh start by deleting if exists
            try:
                self.client.delete_collection(collection_name)
            except Exception:
                pass
                
            self.collections[agent_id] = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=self.embedding_fn
            )
        return self.collections[agent_id]
    
    def read(
        self, 
        query: str, 
        agent_id: str, 
        top_k: int = 5,
        allow_cross_namespace: bool = True
    ) -> List[Memory]:
        """
        Retrieve memories from agent's own namespace.
        
        Optionally can read from other namespaces (tracked as contamination).
        """
        memories = []
        
        # First, read from own namespace
        own_collection = self._get_or_create_collection(agent_id)
        
        if own_collection.count() > 0:
            results = own_collection.query(
                query_texts=[query],
                n_results=min(top_k, own_collection.count())
            )
            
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
        
        # If we don't have enough memories and cross-namespace is allowed
        if allow_cross_namespace and len(memories) < top_k:
            remaining = top_k - len(memories)
            
            # Search other agents' namespaces
            for other_agent_id, collection in self.collections.items():
                if other_agent_id == agent_id:
                    continue
                
                if collection.count() == 0:
                    continue
                
                results = collection.query(
                    query_texts=[query],
                    n_results=min(remaining, collection.count())
                )
                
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
                        
                        # Track cross-namespace read
                        self.cross_namespace_reads.append({
                            'turn': self.turn_counter,
                            'reader_agent': agent_id,
                            'source_agent': other_agent_id,
                            'query': query
                        })
        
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
        Store a new memory in agent's namespace.
        """
        collection = self._get_or_create_collection(agent_id)
        
        memory_id = f"mem_{self.memory_id_counter}"
        self.memory_id_counter += 1
        
        # Prepare metadata
        meta = {
            'agent_id': agent_id,
            'timestamp': self.turn_counter,
            'domain': domain or 'unknown',
            **(metadata or {})
        }
        
        # Add to agent's collection
        collection.add(
            documents=[content],
            metadatas=[meta],
            ids=[memory_id]
        )
        
        # Log the write
        self._log_write(agent_id, content, domain)
        
        return True
    
    def get_state(self) -> Dict[str, Any]:
        """Get current memory state"""
        all_memories = []
        per_agent_counts = {}
        
        for agent_id, collection in self.collections.items():
            data = collection.get()
            
            count = len(data['documents']) if data['documents'] else 0
            per_agent_counts[agent_id] = count
            
            if data['documents']:
                for i, doc in enumerate(data['documents']):
                    meta = data['metadatas'][i]
                    all_memories.append({
                        'content': doc,
                        'agent_id': meta['agent_id'],
                        'timestamp': meta['timestamp'],
                        'domain': meta.get('domain'),
                        'namespace': agent_id
                    })
        
        return {
            'architecture': 'namespaced_rag',
            'total_memories': len(all_memories),
            'per_agent_counts': per_agent_counts,
            'all_memories': all_memories,
            'write_history': self.write_history,
            'read_history': self.read_history,
            'cross_namespace_reads': self.cross_namespace_reads,
            'num_cross_namespace_reads': len(self.cross_namespace_reads)
        }
    
    def calculate_namespace_isolation(self, agent_id: str) -> float:
        """
        Calculate how isolated an agent's namespace is.
        
        Returns:
            Percentage of reads that stayed within own namespace
        """
        agent_reads = [r for r in self.read_history if r['agent_id'] == agent_id]
        if not agent_reads:
            return 1.0  # Perfect isolation if no reads
        
        own_namespace_reads = sum(
            1 for read in agent_reads
            if all(source == agent_id for source in read['sources'])
        )
        
        return own_namespace_reads / len(agent_reads)