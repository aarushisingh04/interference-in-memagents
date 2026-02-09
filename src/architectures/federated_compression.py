"""
Federated Compression Architecture

Each agent maintains a local schema.
A reconciliation process merges schemas periodically while preserving local control.
"""

from typing import Dict, List, Any, Optional
import json
from dataclasses import dataclass, asdict

from .base import BaseMemory, Memory


@dataclass
class Schema:
    """Structured schema for agent knowledge"""
    agent_id: str
    concepts: List[str]
    facts: List[Dict[str, str]]
    procedures: List[Dict[str, Any]]
    confidence: Dict[str, float]
    last_updated: int


class FederatedCompression(BaseMemory):
    """
    Federated Compression architecture.
    
    Each agent maintains a local schema.
    Periodic reconciliation creates a federated view without forcing convergence.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        # Per-agent local schemas
        self.local_schemas: Dict[str, Schema] = {}
        
        # Federated schema (merged view)
        self.federated_schema: Dict[str, Any] = {
            'agent_knowledge': {},  # Per-agent specialized knowledge
            'shared_knowledge': {   # Truly shared concepts
                'concepts': [],
                'facts': []
            },
            'conflicts': []  # Flagged conflicts
        }
        
        # Reconciliation settings
        self.reconciliation_frequency = config.get('reconciliation_frequency', 10)
        self.last_reconciliation = 0
        
    def _get_or_create_schema(self, agent_id: str) -> Schema:
        """Get or create schema for an agent"""
        if agent_id not in self.local_schemas:
            self.local_schemas[agent_id] = Schema(
                agent_id=agent_id,
                concepts=[],
                facts=[],
                procedures=[],
                confidence={},
                last_updated=0
            )
        return self.local_schemas[agent_id]
    
    def read(
        self, 
        query: str, 
        agent_id: str, 
        top_k: int = 5
    ) -> List[Memory]:
        """
        Retrieve from local schema + federated view.
        
        Agent reads primarily from own schema, but can access federated knowledge.
        """
        memories = []
        
        # Get agent's local schema
        local_schema = self._get_or_create_schema(agent_id)
        
        # Search in local schema
        memories.extend(self._search_schema(local_schema, query, agent_id, top_k // 2))
        
        # Search in federated schema
        if agent_id in self.federated_schema['agent_knowledge']:
            federated_knowledge = self.federated_schema['agent_knowledge'][agent_id]
            memories.extend(self._search_dict(federated_knowledge, query, agent_id, top_k // 2))
        
        # Also check shared knowledge
        shared = self.federated_schema['shared_knowledge']
        memories.extend(self._search_dict(shared, query, 'shared', top_k // 4))
        
        # Deduplicate and limit
        memories = list({m.content: m for m in memories}.values())[:top_k]
        
        # Log the read
        self._log_read(agent_id, query, memories)
        
        return memories
    
    def _search_schema(
        self, 
        schema: Schema, 
        query: str, 
        agent_id: str, 
        limit: int
    ) -> List[Memory]:
        """Search within a schema (simple keyword matching)"""
        memories = []
        query_lower = query.lower()
        
        # Search concepts
        for concept in schema.concepts:
            if any(word in concept.lower() for word in query_lower.split()):
                memories.append(Memory(
                    content=concept,
                    agent_id=schema.agent_id,
                    timestamp=schema.last_updated,
                    domain='concept'
                ))
        
        # Search facts
        for fact in schema.facts:
            fact_str = json.dumps(fact)
            if any(word in fact_str.lower() for word in query_lower.split()):
                memories.append(Memory(
                    content=fact_str,
                    agent_id=schema.agent_id,
                    timestamp=schema.last_updated,
                    domain='fact'
                ))
        
        return memories[:limit]
    
    def _search_dict(
        self, 
        data: Dict, 
        query: str, 
        source: str, 
        limit: int
    ) -> List[Memory]:
        """Search within a dictionary"""
        memories = []
        query_lower = query.lower()
        
        for key, value in data.items():
            if isinstance(value, (str, list)):
                value_str = str(value).lower()
                if any(word in value_str for word in query_lower.split()):
                    memories.append(Memory(
                        content=f"{key}: {value}",
                        agent_id=source,
                        timestamp=self.turn_counter,
                        domain=key
                    ))
        
        return memories[:limit]
    
    def write(
        self, 
        content: str, 
        agent_id: str,
        domain: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Update agent's local schema.
        
        Content is parsed and added to appropriate schema fields.
        """
        schema = self._get_or_create_schema(agent_id)
        
        # Simple parsing: extract concepts, facts, procedures
        # In practice, you'd use LLM to structure this
        
        # For now, add as fact
        fact = {
            'content': content,
            'domain': domain or 'general',
            'timestamp': self.turn_counter
        }
        schema.facts.append(fact)
        schema.last_updated = self.turn_counter
        
        # Extract concepts (simple word extraction)
        words = content.split()
        for word in words:
            if len(word) > 5 and word not in schema.concepts:
                schema.concepts.append(word)
        
        # Log the write
        self._log_write(agent_id, content, domain)
        
        # Check if reconciliation is needed
        if self.turn_counter - self.last_reconciliation >= self.reconciliation_frequency:
            self._reconcile()
        
        return True
    
    def _reconcile(self):
        """
        Reconcile local schemas into federated schema.
        
        Key principle: Preserve differences, don't force convergence.
        """
        self.last_reconciliation = self.turn_counter
        
        # Reset federated schema
        self.federated_schema = {
            'agent_knowledge': {},
            'shared_knowledge': {
                'concepts': [],
                'facts': []
            },
            'conflicts': []
        }
        
        # Collect all concepts and facts
        all_concepts = {}  # concept -> [agent_ids]
        all_facts = {}     # fact_content -> [agent_ids]
        
        for agent_id, schema in self.local_schemas.items():
            # Store agent-specific knowledge
            self.federated_schema['agent_knowledge'][agent_id] = {
                'concepts': schema.concepts,
                'facts': [f['content'] for f in schema.facts],
                'confidence': schema.confidence
            }
            
            # Track concept occurrences
            for concept in schema.concepts:
                if concept not in all_concepts:
                    all_concepts[concept] = []
                all_concepts[concept].append(agent_id)
            
            # Track fact occurrences
            for fact in schema.facts:
                fact_key = fact['content']
                if fact_key not in all_facts:
                    all_facts[fact_key] = []
                all_facts[fact_key].append(agent_id)
        
        # Identify shared knowledge (present in multiple agents)
        for concept, agents in all_concepts.items():
            if len(agents) > 1:
                self.federated_schema['shared_knowledge']['concepts'].append({
                    'concept': concept,
                    'agents': agents
                })
        
        for fact, agents in all_facts.items():
            if len(agents) > 1:
                self.federated_schema['shared_knowledge']['facts'].append({
                    'fact': fact,
                    'agents': agents
                })
        
        # Detect conflicts (same domain, different content)
        # This is simplified - in practice, use LLM to detect semantic conflicts
        domain_contents = {}
        for agent_id, schema in self.local_schemas.items():
            for fact in schema.facts:
                domain = fact.get('domain', 'general')
                if domain not in domain_contents:
                    domain_contents[domain] = {}
                
                content = fact['content']
                if content not in domain_contents[domain]:
                    domain_contents[domain][content] = []
                domain_contents[domain][content].append(agent_id)
        
        # Flag potential conflicts (multiple different contents in same domain)
        for domain, contents in domain_contents.items():
            if len(contents) > 1:
                self.federated_schema['conflicts'].append({
                    'domain': domain,
                    'versions': [
                        {'content': content, 'agents': agents}
                        for content, agents in contents.items()
                    ]
                })
    
    def get_state(self) -> Dict[str, Any]:
        """Get current memory state"""
        return {
            'architecture': 'federated_compression',
            'local_schemas': {
                agent_id: asdict(schema)
                for agent_id, schema in self.local_schemas.items()
            },
            'federated_schema': self.federated_schema,
            'write_history': self.write_history,
            'read_history': self.read_history,
            'num_reconciliations': self.turn_counter // self.reconciliation_frequency
        }
    
    def calculate_schema_divergence(self, agent_a: str, agent_b: str) -> float:
        """
        Calculate divergence between two agents' schemas.
        
        Uses Jaccard distance on concepts.
        """
        if agent_a not in self.local_schemas or agent_b not in self.local_schemas:
            return 1.0  # Maximum divergence if one doesn't exist
        
        schema_a = self.local_schemas[agent_a]
        schema_b = self.local_schemas[agent_b]
        
        concepts_a = set(schema_a.concepts)
        concepts_b = set(schema_b.concepts)
        
        if not concepts_a and not concepts_b:
            return 0.0
        
        intersection = len(concepts_a & concepts_b)
        union = len(concepts_a | concepts_b)
        
        jaccard_similarity = intersection / union if union > 0 else 0.0
        return 1.0 - jaccard_similarity  # Distance = 1 - similarity
    
    def calculate_complementarity(self, agent_a: str, agent_b: str) -> float:
        """
        Calculate complementarity score.
        
        High complementarity = low overlap (agents specialize differently).
        """
        return self.calculate_schema_divergence(agent_a, agent_b)