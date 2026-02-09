"""
Metrics Module

Calculate all evaluation metrics for multi-agent memory experiments.
"""

from .individual import calculate_task_completion, calculate_response_quality
from .interference import calculate_cross_contamination, calculate_write_conflicts
from .specialization import calculate_domain_purity, calculate_complementarity
from .convergence import calculate_all_convergence_metrics


def calculate_all_metrics(result: dict, memory, llm_evaluator=None) -> dict:
    """
    Calculate all metrics for an experiment.
    
    Args:
        result: Scenario result dictionary
        memory: Memory architecture instance
        llm_evaluator: Optional LLMMetricEvaluator instance for deep metrics
        
    Returns:
        Complete metrics dictionary
    """
    memory_state = memory.get_state()
    scenario_name = result.get('scenario_name', 'unknown')
    agent_ids = result.get('agent_ids', [])
    turn_results = result.get('turn_results', [])
    
    # Individual performance metrics
    individual = {
        'task_completion': result.get('evaluation', {}).get('task_completion', 0),
    }
    
    # Add scenario-specific metrics
    if 'average_quality' in result.get('evaluation', {}):
        individual['response_quality'] = result['evaluation']['average_quality']
    if 'coverage' in result.get('evaluation', {}):
        individual['coverage'] = result['evaluation']['coverage']
    
    # Interference metrics
    interference = calculate_interference_metrics(memory_state, result)
    
    # Specialization metrics  
    specialization = calculate_specialization_metrics(memory_state, result)
    
    # Collective metrics
    collective = {
        'joint_success_rate': individual['task_completion'],
        'redundancy_rate': result.get('evaluation', {}).get('redundancy_rate', 0),
        'handoff_count': result.get('evaluation', {}).get('handoff_count', 0),
    }

    # Deep Metrics (LLM-based)
    deep_metrics = {}
    if llm_evaluator:
        print("Calculating deep metrics (this may take a while)...")
        
        # 1. LLM-based Domain Purity
        # Sample writes to avoid huge costs (e.g., last 10 writes per agent)
        write_history = memory_state.get('write_history', [])
        purity_scores = []
        
        # Define domains based on scenario (simplified mapping)
        valid_domains = ['technical', 'billing'] if 'Customer' in scenario_name else ['backend', 'frontend']
        
        for write in write_history[-20:]: # Last 20 writes only
            content = write.get('content', '')
            agent_id = write.get('agent_id')
            # Expected domain is usually the agent_id in our setup
            expected = agent_id 
            
            evaluated_domain = llm_evaluator.judge_domain_purity(content, valid_domains)
            purity_scores.append(1.0 if evaluated_domain == expected else 0.0)
            
        deep_metrics['llm_domain_purity'] = sum(purity_scores) / len(purity_scores) if purity_scores else 0.0
        
        # 2. LLM-based Retrieval Relevance
        # Sample reads
        read_history = memory_state.get('read_history', [])
        relevance_scores = []
        
        for read in read_history[-20:]:
            query = read.get('query', '')
            contents = read.get('retrieved_contents', [])
            
            if not contents:
                continue
                
            # Judge relevance of the top retrieved item to save costs
            top_content = contents[0]
            
            score = llm_evaluator.judge_retrieval_relevance(query, top_content)
            relevance_scores.append(score)
            
        deep_metrics['llm_retrieval_relevance'] = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0
        
    metrics = {
        'individual': individual,
        'interference': interference,
        'specialization': specialization,
        'collective': collective,
        'convergence': calculate_all_convergence_metrics(memory_state, turn_results, agent_ids),
        'memory_stats': {
            'total_writes': len(memory_state.get('write_history', [])),
            'total_reads': len(memory_state.get('read_history', [])),
            'architecture': memory_state.get('architecture', 'unknown')
        }
    }
    
    if deep_metrics:
        metrics['deep'] = deep_metrics
        
    return metrics

    
    # Convergence and diversity metrics (for plots)



def calculate_interference_metrics(memory_state: dict, result: dict) -> dict:
    """Calculate interference-related metrics"""
    return {
        'cross_contamination_rate': calculate_cross_contamination(memory_state),
        'write_conflicts': calculate_write_conflicts(memory_state),
        'retrieval_pollution': calculate_retrieval_pollution(memory_state)
    }


def calculate_specialization_metrics(memory_state: dict, result: dict) -> dict:
    """Calculate specialization-related metrics"""
    agent_ids = result.get('agent_ids', [])
    
    if not agent_ids:
        return {
            'avg_domain_purity': 0,
            'complementarity_score': 0,
            'per_agent_purity': {}
        }
    
    # Calculate per-agent domain purity
    per_agent_purity = {}
    for agent_id in agent_ids:
        per_agent_purity[agent_id] = calculate_domain_purity(memory_state, agent_id)
    
    # Calculate complementarity between agent pairs
    complementarity = calculate_complementarity(memory_state, agent_ids)
    
    return {
        'avg_domain_purity': sum(per_agent_purity.values()) / len(per_agent_purity) if per_agent_purity else 0,
        'complementarity_score': complementarity,
        'per_agent_purity': per_agent_purity
    }


def calculate_retrieval_pollution(memory_state: dict) -> float:
    """Calculate retrieval pollution rate"""
    read_history = memory_state.get('read_history', [])
    if not read_history:
        return 0.0
    
    # Count reads with many different sources
    pollution_count = 0
    for read in read_history:
        sources = read.get('sources', [])
        unique_sources = len(set(sources))
        if unique_sources > 2:  # More than 2 different sources = pollution
            pollution_count += 1
    
    return pollution_count / len(read_history)


__all__ = [
    'calculate_all_metrics',
    'calculate_task_completion',
    'calculate_response_quality',
    'calculate_cross_contamination',
    'calculate_write_conflicts',
    'calculate_domain_purity',
    'calculate_complementarity'
]
