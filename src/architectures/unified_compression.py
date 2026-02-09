"""
Unified Compression Architecture

All agents contribute to a single shared schema (ACC-style).
Merges happen after each agent turn with last-write-wins.
"""

from typing import Dict, List, Any, Optional
import json
from dataclasses import dataclass, asdict, field

from .base import BaseMemory, Memory


@dataclass
class UnifiedSchema:
    """
    ACC-style unified schema for all agents.
    Based on Agent Cognitive Compressor (Yang et al., 2025).
    """
    concepts: List[str] = field(default_factory=list)
    facts: List[Dict[str, Any]] = field(default_factory=list)
    procedures: List[Dict[str, Any]] = field(default_factory=list)
    entities: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    last_updated_by: str = ""
    last_updated_turn: int = 0
    update_history: List[Dict[str, Any]] = field(default_factory=list)


class UnifiedCompression(BaseMemory):
    """
    Unified Compression architecture.
    
    Single shared schema that all agents contribute to.
    Merge operation (last-write-wins) occurs after each agent's turn.
    
    Key characteristics:
    - Agents compete for schema space
    - Last-write-wins causes information loss
    - Schema thrashing when agents have different specializations
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Single unified schema
        self.schema = UnifiedSchema()
        
        # Track schema changes for analysis
        self.schema_versions = []
        self.merge_conflicts = []
        self.overwrites = []
        
        # Configuration
        self.max_concepts = config.get('max_concepts', 50)
        self.max_facts = config.get('max_facts', 100)
        self.max_procedures = config.get('max_procedures', 30)
    
    def read(
        self, 
        query: str, 
        agent_id: str, 
        top_k: int = 5
    ) -> List[Memory]:
        """
        Retrieve from the unified schema using keyword matching.
        
        All agents read from the same schema.
        """
        memories = []
        query_lower = query.lower()
        query_words = set(query_lower.split())
        
        # Search concepts
        for concept in self.schema.concepts:
            if any(word in concept.lower() for word in query_words):
                memories.append(Memory(
                    content=f"Concept: {concept}",
                    agent_id=self.schema.last_updated_by or 'system',
                    timestamp=self.schema.last_updated_turn,
                    domain='concept'
                ))
        
        # Search facts
        for fact in self.schema.facts:
            fact_str = json.dumps(fact)
            if any(word in fact_str.lower() for word in query_words):
                memories.append(Memory(
                    content=f"Fact: {fact.get('content', fact_str)}",
                    agent_id=fact.get('source_agent', 'unknown'),
                    timestamp=fact.get('turn', 0),
                    domain=fact.get('domain', 'general')
                ))
        
        # Search procedures
        for proc in self.schema.procedures:
            proc_str = json.dumps(proc)
            if any(word in proc_str.lower() for word in query_words):
                memories.append(Memory(
                    content=f"Procedure: {proc.get('name', 'unnamed')}: {proc.get('steps', [])}",
                    agent_id=proc.get('source_agent', 'unknown'),
                    timestamp=proc.get('turn', 0),
                    domain=proc.get('domain', 'general')
                ))
        
        # Search entities
        for entity_name, entity_data in self.schema.entities.items():
            if any(word in entity_name.lower() for word in query_words):
                memories.append(Memory(
                    content=f"Entity {entity_name}: {json.dumps(entity_data)}",
                    agent_id=entity_data.get('source_agent', 'unknown'),
                    timestamp=entity_data.get('turn', 0),
                    domain=entity_data.get('domain', 'general')
                ))
        
        # Limit results
        memories = memories[:top_k]
        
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
        Update the unified schema with new content.
        
        ACC-style merge with last-write-wins for conflicts.
        """
        # Save current state for conflict detection
        old_concepts = set(self.schema.concepts)
        
        # Parse content into schema updates
        # In practice, you'd use LLM for structured extraction
        # Here we do simple extraction
        
        # Extract and add concepts (simple word extraction)
        new_concepts = self._extract_concepts(content)
        
        # Check for overwrites (concepts being replaced)
        for concept in new_concepts:
            if concept in old_concepts:
                self.overwrites.append({
                    'turn': self.turn_counter,
                    'agent': agent_id,
                    'type': 'concept_overwrite',
                    'concept': concept
                })
        
        # Merge concepts (with limit - last-write-wins when full)
        for concept in new_concepts:
            if concept not in self.schema.concepts:
                if len(self.schema.concepts) >= self.max_concepts:
                    # Remove oldest concept (first in list) - last-write-wins
                    removed = self.schema.concepts.pop(0)
                    self.merge_conflicts.append({
                        'turn': self.turn_counter,
                        'agent': agent_id,
                        'type': 'concept_eviction',
                        'removed': removed,
                        'added': concept
                    })
                self.schema.concepts.append(concept)
        
        # Add fact
        fact = {
            'content': content,
            'domain': domain or 'general',
            'source_agent': agent_id,
            'turn': self.turn_counter
        }
        
        # Check for duplicate/conflicting facts
        existing_similar = self._find_similar_fact(content)
        if existing_similar:
            # Last-write-wins: replace existing
            self.schema.facts.remove(existing_similar)
            self.merge_conflicts.append({
                'turn': self.turn_counter,
                'agent': agent_id,
                'type': 'fact_override',
                'old': existing_similar,
                'new': fact
            })
        
        # Add fact (with limit)
        if len(self.schema.facts) >= self.max_facts:
            removed = self.schema.facts.pop(0)
            self.merge_conflicts.append({
                'turn': self.turn_counter,
                'agent': agent_id,
                'type': 'fact_eviction',
                'removed': removed
            })
        self.schema.facts.append(fact)
        
        # Update metadata
        self.schema.last_updated_by = agent_id
        self.schema.last_updated_turn = self.turn_counter
        self.schema.update_history.append({
            'agent': agent_id,
            'turn': self.turn_counter,
            'domain': domain
        })
        
        # Save schema version for analysis
        self.schema_versions.append({
            'turn': self.turn_counter,
            'agent': agent_id,
            'num_concepts': len(self.schema.concepts),
            'num_facts': len(self.schema.facts),
            'domain': domain
        })
        
        # Log the write
        self._log_write(agent_id, content, domain)
        
        return True
    
    def _extract_concepts(self, content: str) -> List[str]:
        """Extract concepts from content (simplified)"""
        # In practice, use LLM for better extraction
        words = content.split()
        concepts = []
        for word in words:
            # Keep significant words as concepts
            clean_word = word.strip('.,!?()[]{}":;')
            if len(clean_word) > 5 and clean_word.isalpha():
                concepts.append(clean_word.lower())
        return concepts[:10]  # Limit per write
    
    def _find_similar_fact(self, content: str) -> Optional[Dict]:
        """Find existing fact similar to content"""
        content_words = set(content.lower().split())
        
        for fact in self.schema.facts:
            fact_words = set(fact.get('content', '').lower().split())
            # Simple similarity: >50% word overlap
            if len(content_words & fact_words) > len(content_words) * 0.5:
                return fact
        
        return None
    
    def get_state(self) -> Dict[str, Any]:
        """Get current memory state"""
        return {
            'architecture': 'unified_compression',
            'schema': asdict(self.schema),
            'num_concepts': len(self.schema.concepts),
            'num_facts': len(self.schema.facts),
            'num_procedures': len(self.schema.procedures),
            'num_entities': len(self.schema.entities),
            'write_history': self.write_history,
            'read_history': self.read_history,
            'schema_versions': self.schema_versions,
            'merge_conflicts': self.merge_conflicts,
            'num_conflicts': len(self.merge_conflicts),
            'num_overwrites': len(self.overwrites)
        }
    
    def calculate_schema_thrashing(self) -> float:
        """
        Calculate schema thrashing rate.
        
        High thrashing = frequent alternation between different domain content.
        """
        if len(self.schema_versions) < 2:
            return 0.0
        
        domain_changes = 0
        for i in range(1, len(self.schema_versions)):
            prev_domain = self.schema_versions[i-1].get('domain')
            curr_domain = self.schema_versions[i].get('domain')
            if prev_domain != curr_domain and prev_domain and curr_domain:
                domain_changes += 1
        
        return domain_changes / (len(self.schema_versions) - 1)
    
    def calculate_information_loss(self) -> float:
        """
        Calculate information loss rate from evictions and overwrites.
        """
        total_writes = len(self.write_history)
        if total_writes == 0:
            return 0.0
        
        loss_events = len([c for c in self.merge_conflicts 
                          if c['type'] in ('concept_eviction', 'fact_eviction', 'fact_override')])
        
        return loss_events / total_writes
