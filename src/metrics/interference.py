"""
Interference Metrics

Metrics for measuring memory interference between agents.
"""

from typing import Dict, Any, List


def calculate_cross_contamination(memory_state: Dict[str, Any]) -> float:
    """
    Calculate cross-contamination rate.
    
    Cross-contamination occurs when an agent retrieves memories from
    domains outside their specialization.
    
    Args:
        memory_state: Memory architecture state dictionary
        
    Returns:
        Cross-contamination rate (0.0 to 1.0)
    """
    read_history = memory_state.get('read_history', [])
    
    if not read_history:
        return 0.0
    
    contaminated_reads = 0
    total_reads = 0
    
    for read in read_history:
        reader_agent = read.get('agent_id', '')
        sources = read.get('sources', [])
        
        if not sources:
            continue
        
        total_reads += 1
        
        # Check if any retrieved memories are from other agents
        other_agent_sources = [s for s in sources if s != reader_agent]
        if other_agent_sources:
            contaminated_reads += 1
    
    return contaminated_reads / total_reads if total_reads > 0 else 0.0


def calculate_cross_contamination_detailed(
    memory_state: Dict[str, Any],
    agent_domains: Dict[str, str]
) -> Dict[str, Any]:
    """
    Calculate detailed cross-contamination metrics.
    
    Args:
        memory_state: Memory state dictionary
        agent_domains: Mapping of agent_id to primary domain
        
    Returns:
        Detailed contamination metrics
    """
    read_history = memory_state.get('read_history', [])
    
    per_agent_contamination = {}
    contamination_matrix = {}  # (reader, source) -> count
    
    for read in read_history:
        reader = read.get('agent_id', '')
        sources = read.get('sources', [])
        
        if reader not in per_agent_contamination:
            per_agent_contamination[reader] = {'total': 0, 'contaminated': 0}
        
        per_agent_contamination[reader]['total'] += 1
        
        for source in sources:
            key = (reader, source)
            contamination_matrix[key] = contamination_matrix.get(key, 0) + 1
            
            if source != reader:
                per_agent_contamination[reader]['contaminated'] += 1
                break  # Count each read only once
    
    # Calculate per-agent rates
    per_agent_rates = {}
    for agent, counts in per_agent_contamination.items():
        rate = counts['contaminated'] / counts['total'] if counts['total'] > 0 else 0
        per_agent_rates[agent] = rate
    
    return {
        'per_agent_rates': per_agent_rates,
        'average_rate': sum(per_agent_rates.values()) / len(per_agent_rates) if per_agent_rates else 0,
        'contamination_matrix': {f"{k[0]}->{k[1]}": v for k, v in contamination_matrix.items()}
    }


def calculate_write_conflicts(memory_state: Dict[str, Any]) -> int:
    """
    Calculate number of write conflicts.
    
    Conflicts occur in compression architectures when agents overwrite
    or evict each other's content.
    
    Args:
        memory_state: Memory state dictionary
        
    Returns:
        Number of write conflicts
    """
    # Check for merge conflicts in compression architectures
    merge_conflicts = memory_state.get('merge_conflicts', [])
    if merge_conflicts:
        return len(merge_conflicts)
    
    # Check for conflicts in federated schema
    federated_schema = memory_state.get('federated_schema', {})
    conflicts = federated_schema.get('conflicts', [])
    if conflicts:
        return len(conflicts)
    
    return 0


def calculate_write_conflict_rate(memory_state: Dict[str, Any]) -> float:
    """
    Calculate write conflict rate (conflicts per write).
    
    Args:
        memory_state: Memory state dictionary
        
    Returns:
        Conflict rate (conflicts / total writes)
    """
    total_writes = len(memory_state.get('write_history', []))
    conflicts = calculate_write_conflicts(memory_state)
    
    return conflicts / total_writes if total_writes > 0 else 0.0


def calculate_schema_thrashing(memory_state: Dict[str, Any]) -> float:
    """
    Calculate schema thrashing rate (for compression architectures).
    
    Thrashing occurs when the schema alternates frequently between
    different domain content.
    
    Args:
        memory_state: Memory state dictionary
        
    Returns:
        Thrashing rate (0.0 to 1.0)
    """
    schema_versions = memory_state.get('schema_versions', [])
    
    if len(schema_versions) < 2:
        return 0.0
    
    domain_changes = 0
    for i in range(1, len(schema_versions)):
        prev_domain = schema_versions[i-1].get('domain')
        curr_domain = schema_versions[i].get('domain')
        
        if prev_domain and curr_domain and prev_domain != curr_domain:
            domain_changes += 1
    
    return domain_changes / (len(schema_versions) - 1)


def calculate_information_loss(memory_state: Dict[str, Any]) -> float:
    """
    Calculate information loss rate from evictions and overwrites.
    
    Args:
        memory_state: Memory state dictionary
        
    Returns:
        Information loss rate (0.0 to 1.0)
    """
    merge_conflicts = memory_state.get('merge_conflicts', [])
    overwrites = memory_state.get('overwrites', [])
    total_writes = len(memory_state.get('write_history', []))
    
    if total_writes == 0:
        return 0.0
    
    # Count loss events
    evictions = len([c for c in merge_conflicts 
                    if c.get('type') in ('concept_eviction', 'fact_eviction')])
    overwrite_count = len([c for c in merge_conflicts 
                          if c.get('type') == 'fact_override'])
    overwrite_count += len(overwrites)
    
    loss_events = evictions + overwrite_count
    
    return loss_events / total_writes


def calculate_retrieval_relevance(memory_state: Dict[str, Any]) -> float:
    """
    Calculate average retrieval relevance.
    
    Higher relevance = agents retrieve from appropriate sources.
    
    Args:
        memory_state: Memory state dictionary
        
    Returns:
        Average relevance score (0.0 to 1.0)
    """
    read_history = memory_state.get('read_history', [])
    
    if not read_history:
        return 0.0
    
    relevance_scores = []
    
    for read in read_history:
        reader = read.get('agent_id', '')
        sources = read.get('sources', [])
        
        if not sources:
            continue
        
        # Calculate relevance as proportion of own-agent retrievals
        own_retrievals = sum(1 for s in sources if s == reader)
        relevance = own_retrievals / len(sources)
        relevance_scores.append(relevance)
    
    return sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0
