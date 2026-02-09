"""
Base memory architecture interface.
All memory architectures inherit from this class.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
from dataclasses import dataclass


@dataclass
class Memory:
    """A single memory entry"""
    content: str
    agent_id: str
    timestamp: int
    domain: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class BaseMemory(ABC):
    """
    Base class for all memory architectures.
    
    All memory architectures must implement:
    - read(query, agent_id): Retrieve relevant memories
    - write(content, agent_id): Store new memory
    - get_state(): Get current memory state for analysis
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize memory architecture.
        
        Args:
            config: Configuration dictionary with architecture-specific settings
        """
        self.config = config
        self.turn_counter = 0
        self.write_history = []  # Track all writes for analysis
        self.read_history = []   # Track all reads for analysis
        
    @abstractmethod
    def read(
        self, 
        query: str, 
        agent_id: str, 
        top_k: int = 5
    ) -> List[Memory]:
        """
        Retrieve relevant memories for a query.
        
        Args:
            query: Query string
            agent_id: ID of agent making the query
            top_k: Number of memories to retrieve
            
        Returns:
            List of Memory objects
        """
        pass
    
    @abstractmethod
    def write(
        self, 
        content: str, 
        agent_id: str,
        domain: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Store a new memory.
        
        Args:
            content: Memory content
            agent_id: ID of agent storing the memory
            domain: Optional domain tag (e.g., "technical", "billing")
            metadata: Optional additional metadata
            
        Returns:
            True if write successful, False otherwise
        """
        pass
    
    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """
        Get current memory state for analysis.
        
        Returns:
            Dictionary containing:
            - all_memories: All stored memories
            - write_history: History of write operations
            - read_history: History of read operations
            - architecture_specific_state: Any architecture-specific state
        """
        pass
    
    def increment_turn(self):
        """Increment turn counter (called by scenario after each turn)"""
        self.turn_counter += 1
    
    def _log_write(self, agent_id: str, content: str, domain: Optional[str] = None):
        """Log write operation for analysis"""
        self.write_history.append({
            'turn': self.turn_counter,
            'agent_id': agent_id,
            'content': content,
            'domain': domain
        })
    
    def _log_read(
        self, 
        agent_id: str, 
        query: str, 
        retrieved: List[Memory]
    ):
        """Log read operation for analysis"""
        self.read_history.append({
            'turn': self.turn_counter,
            'agent_id': agent_id,
            'query': query,
            'num_retrieved': len(retrieved),
            'sources': [m.agent_id for m in retrieved],
            'retrieved_contents': [m.content for m in retrieved]
        })
    
    def calculate_cross_contamination(self, agent_id: str) -> float:
        """
        Calculate cross-contamination rate for an agent.
        
        Returns:
            Percentage of reads that retrieved memories from wrong domain
        """
        agent_reads = [r for r in self.read_history if r['agent_id'] == agent_id]
        if not agent_reads:
            return 0.0
        
        contaminated_reads = 0
        for read in agent_reads:
            # Count how many retrieved memories are from other agents
            other_agent_retrievals = sum(
                1 for source in read['sources'] 
                if source != agent_id
            )
            if other_agent_retrievals > 0:
                contaminated_reads += 1
        
        return contaminated_reads / len(agent_reads)
    
    def calculate_domain_purity(self, agent_id: str, primary_domain: str) -> float:
        """
        Calculate domain purity for an agent.
        
        Args:
            agent_id: Agent ID
            primary_domain: Agent's primary domain (e.g., "backend", "technical")
            
        Returns:
            Percentage of agent's memories that are in primary domain
        """
        agent_writes = [w for w in self.write_history if w['agent_id'] == agent_id]
        if not agent_writes:
            return 0.0
        
        primary_domain_writes = sum(
            1 for w in agent_writes 
            if w.get('domain') == primary_domain
        )
        
        return primary_domain_writes / len(agent_writes)