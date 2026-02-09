"""
Specialization Metrics

Metrics for measuring agent specialization and complementarity.
"""

from typing import Dict, Any, List, Set


def calculate_domain_purity(memory_state: Dict[str, Any], agent_id: str) -> float:
    """
    Calculate domain purity for an agent.
    
    Domain purity measures what percentage of an agent's memories
    are in their primary domain.
    
    Args:
        memory_state: Memory state dictionary
        agent_id: Agent ID to calculate purity for
        
    Returns:
        Domain purity (0.0 to 1.0)
    """
    write_history = memory_state.get('write_history', [])
    
    # Filter writes by this agent
    agent_writes = [w for w in write_history if w.get('agent_id') == agent_id]
    
    if not agent_writes:
        return 0.0
    
    # Determine primary domain (most common domain in agent's writes)
    domain_counts = {}
    for write in agent_writes:
        domain = write.get('domain', 'unknown')
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
    
    if not domain_counts:
        return 0.0
    
    # Primary domain = most frequent
    primary_domain = max(domain_counts, key=domain_counts.get)
    primary_count = domain_counts[primary_domain]
    
    return primary_count / len(agent_writes)


def calculate_domain_purity_with_known_domain(
    memory_state: Dict[str, Any],
    agent_id: str,
    expected_domain: str
) -> float:
    """
    Calculate domain purity against a known expected domain.
    
    Args:
        memory_state: Memory state dictionary
        agent_id: Agent ID
        expected_domain: Expected primary domain for this agent
        
    Returns:
        Domain purity (0.0 to 1.0)
    """
    write_history = memory_state.get('write_history', [])
    
    agent_writes = [w for w in write_history if w.get('agent_id') == agent_id]
    
    if not agent_writes:
        return 0.0
    
    matching_domain = sum(1 for w in agent_writes 
                         if w.get('domain') == expected_domain)
    
    return matching_domain / len(agent_writes)


def calculate_complementarity(
    memory_state: Dict[str, Any],
    agent_ids: List[str]
) -> float:
    """
    Calculate complementarity score between agents.
    
    Complementarity = 1 - overlap in memory content.
    High complementarity means agents specialize in different areas.
    
    Args:
        memory_state: Memory state dictionary
        agent_ids: List of agent IDs
        
    Returns:
        Complementarity score (0.0 to 1.0)
    """
    if len(agent_ids) < 2:
        return 0.0
    
    # Get each agent's memory content
    write_history = memory_state.get('write_history', [])
    
    agent_content: Dict[str, Set[str]] = {aid: set() for aid in agent_ids}
    
    for write in write_history:
        agent = write.get('agent_id')
        if agent in agent_content:
            content = write.get('content', '')
            # Extract keywords
            keywords = set(content.lower().split())
            agent_content[agent].update(keywords)
    
    # Calculate pairwise complementarity
    complementarity_scores = []
    
    for i, agent_a in enumerate(agent_ids):
        for agent_b in agent_ids[i+1:]:
            content_a = agent_content[agent_a]
            content_b = agent_content[agent_b]
            
            if content_a or content_b:
                intersection = len(content_a & content_b)
                union = len(content_a | content_b)
                overlap = intersection / union if union > 0 else 0
                complementarity = 1 - overlap
                complementarity_scores.append(complementarity)
    
    return sum(complementarity_scores) / len(complementarity_scores) if complementarity_scores else 0.0


def calculate_schema_complementarity(
    memory_state: Dict[str, Any],
    agent_ids: List[str]
) -> float:
    """
    Calculate complementarity for compression architectures using schema content.
    
    Args:
        memory_state: Memory state dictionary
        agent_ids: List of agent IDs
        
    Returns:
        Schema complementarity score (0.0 to 1.0)
    """
    local_schemas = memory_state.get('local_schemas', {})
    
    if not local_schemas or len(agent_ids) < 2:
        return 0.0
    
    # Get concepts from each agent's schema
    agent_concepts: Dict[str, Set[str]] = {}
    
    for agent_id in agent_ids:
        schema = local_schemas.get(agent_id, {})
        concepts = set(schema.get('concepts', []))
        agent_concepts[agent_id] = concepts
    
    # Calculate pairwise complementarity
    complementarity_scores = []
    
    for i, agent_a in enumerate(agent_ids):
        for agent_b in agent_ids[i+1:]:
            concepts_a = agent_concepts.get(agent_a, set())
            concepts_b = agent_concepts.get(agent_b, set())
            
            if concepts_a or concepts_b:
                intersection = len(concepts_a & concepts_b)
                union = len(concepts_a | concepts_b)
                overlap = intersection / union if union > 0 else 0
                complementarity = 1 - overlap
                complementarity_scores.append(complementarity)
    
    return sum(complementarity_scores) / len(complementarity_scores) if complementarity_scores else 0.0


def calculate_retrieval_locality(memory_state: Dict[str, Any], agent_id: str) -> float:
    """
    Calculate retrieval locality for an agent.
    
    Locality = percentage of retrievals from own writes vs others.
    
    Args:
        memory_state: Memory state dictionary
        agent_id: Agent ID
        
    Returns:
        Retrieval locality (0.0 to 1.0)
    """
    read_history = memory_state.get('read_history', [])
    
    agent_reads = [r for r in read_history if r.get('agent_id') == agent_id]
    
    if not agent_reads:
        return 1.0  # No reads = perfect locality (vacuously true)
    
    local_retrieval_count = 0
    total_retrievals = 0
    
    for read in agent_reads:
        sources = read.get('sources', [])
        total_retrievals += len(sources)
        local_retrieval_count += sum(1 for s in sources if s == agent_id)
    
    return local_retrieval_count / total_retrievals if total_retrievals > 0 else 1.0


def calculate_specialization_trajectory(
    memory_state: Dict[str, Any],
    agent_id: str,
    window_size: int = 10
) -> List[float]:
    """
    Calculate specialization trajectory over time.
    
    Shows how domain purity changes over turns.
    
    Args:
        memory_state: Memory state dictionary
        agent_id: Agent ID
        window_size: Size of sliding window
        
    Returns:
        List of purity scores over time
    """
    write_history = memory_state.get('write_history', [])
    
    agent_writes = [w for w in write_history if w.get('agent_id') == agent_id]
    
    if len(agent_writes) < window_size:
        return [calculate_domain_purity(memory_state, agent_id)]
    
    # Determine primary domain
    all_domains = [w.get('domain', 'unknown') for w in agent_writes]
    domain_counts = {}
    for d in all_domains:
        domain_counts[d] = domain_counts.get(d, 0) + 1
    primary_domain = max(domain_counts, key=domain_counts.get)
    
    # Calculate purity over sliding windows
    trajectory = []
    for i in range(len(agent_writes) - window_size + 1):
        window = agent_writes[i:i + window_size]
        matching = sum(1 for w in window if w.get('domain') == primary_domain)
        trajectory.append(matching / window_size)
    
    return trajectory


def calculate_emergent_roles(memory_state: Dict[str, Any]) -> Dict[str, str]:
    """
    Identify emergent roles based on memory content.
    
    Returns mapping of agent_id to detected specialty.
    
    Args:
        memory_state: Memory state dictionary
        
    Returns:
        Dictionary mapping agent_id to detected role
    """
    write_history = memory_state.get('write_history', [])
    
    # Collect domains per agent
    agent_domains: Dict[str, Dict[str, int]] = {}
    
    for write in write_history:
        agent = write.get('agent_id')
        domain = write.get('domain', 'unknown')
        
        if agent not in agent_domains:
            agent_domains[agent] = {}
        agent_domains[agent][domain] = agent_domains[agent].get(domain, 0) + 1
    
    # Determine primary role for each agent
    roles = {}
    for agent, domains in agent_domains.items():
        if domains:
            primary = max(domains, key=domains.get)
            confidence = domains[primary] / sum(domains.values())
            roles[agent] = f"{primary} (confidence: {confidence:.2f})"
        else:
            roles[agent] = "unknown"
    
    return roles
