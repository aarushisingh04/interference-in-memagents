"""
Convergence and Diversity Metrics

Metrics for tracking how agents' knowledge/responses converge or diverge over time.
These provide better plots for research papers.
"""

import re
from typing import Dict, List, Set, Tuple, Any
from collections import defaultdict
import numpy as np


def calculate_memory_convergence(memory_state: dict, turn_results: List[dict]) -> Dict[str, Any]:
    """
    Calculate memory convergence over time.
    
    Measures how similar agents' memories become as the experiment progresses.
    High convergence = agents are storing similar information (interference).
    
    Returns:
        Dictionary with:
        - per_turn_similarity: List of similarity scores per turn
        - final_convergence: Final convergence score
        - convergence_trend: Slope of convergence over time
    """
    write_history = memory_state.get('write_history', [])
    
    if not write_history:
        return {
            'per_turn_similarity': [],
            'final_convergence': 0.0,
            'convergence_trend': 0.0
        }
    
    # Group memories by turn and agent
    memories_by_turn = defaultdict(lambda: defaultdict(list))
    for write in write_history:
        turn = write.get('turn', 0)
        agent_id = write.get('agent_id', 'unknown')
        content = write.get('content', '')
        memories_by_turn[turn][agent_id].append(content)
    
    # Calculate vocabulary overlap per turn
    per_turn_similarity = []
    cumulative_vocab = defaultdict(set)  # agent_id -> set of terms
    
    for turn in sorted(memories_by_turn.keys()):
        turn_data = memories_by_turn[turn]
        
        # Update cumulative vocabulary for each agent
        for agent_id, contents in turn_data.items():
            for content in contents:
                terms = _extract_terms(content)
                cumulative_vocab[agent_id].update(terms)
        
        # Calculate pairwise Jaccard similarity
        agent_ids = list(cumulative_vocab.keys())
        if len(agent_ids) >= 2:
            similarities = []
            for i in range(len(agent_ids)):
                for j in range(i + 1, len(agent_ids)):
                    vocab_i = cumulative_vocab[agent_ids[i]]
                    vocab_j = cumulative_vocab[agent_ids[j]]
                    if vocab_i or vocab_j:
                        jaccard = len(vocab_i & vocab_j) / len(vocab_i | vocab_j)
                        similarities.append(jaccard)
            
            avg_similarity = sum(similarities) / len(similarities) if similarities else 0
            per_turn_similarity.append(avg_similarity)
        else:
            per_turn_similarity.append(0.0)
    
    # Calculate trend (linear regression slope)
    if len(per_turn_similarity) >= 2:
        x = np.arange(len(per_turn_similarity))
        slope = np.polyfit(x, per_turn_similarity, 1)[0]
    else:
        slope = 0.0
    
    return {
        'per_turn_similarity': per_turn_similarity,
        'final_convergence': per_turn_similarity[-1] if per_turn_similarity else 0.0,
        'convergence_trend': float(slope)
    }


def calculate_response_diversity(turn_results: List[dict]) -> Dict[str, Any]:
    """
    Calculate how diverse agent responses are to the same task.
    
    Low diversity = agents are giving similar answers (homogenization).
    
    Returns:
        Dictionary with:
        - per_turn_diversity: List of diversity scores per turn
        - avg_diversity: Average diversity across all turns
        - diversity_trend: How diversity changes over time
    """
    per_turn_diversity = []
    
    for turn_data in turn_results:
        actions = turn_data.get('agent_actions', [])
        
        if len(actions) < 2:
            per_turn_diversity.append(1.0)  # Single agent = max diversity (no comparison)
            continue
        
        # Extract response texts
        responses = [action.get('response', '') for action in actions]
        
        # Calculate pairwise diversity (1 - Jaccard similarity)
        diversities = []
        for i in range(len(responses)):
            for j in range(i + 1, len(responses)):
                terms_i = _extract_terms(responses[i])
                terms_j = _extract_terms(responses[j])
                
                if terms_i or terms_j:
                    jaccard = len(terms_i & terms_j) / len(terms_i | terms_j)
                    diversity = 1 - jaccard  # Higher = more different
                    diversities.append(diversity)
        
        avg_diversity = sum(diversities) / len(diversities) if diversities else 1.0
        per_turn_diversity.append(avg_diversity)
    
    # Calculate trend
    if len(per_turn_diversity) >= 2:
        x = np.arange(len(per_turn_diversity))
        slope = np.polyfit(x, per_turn_diversity, 1)[0]
    else:
        slope = 0.0
    
    return {
        'per_turn_diversity': per_turn_diversity,
        'avg_diversity': sum(per_turn_diversity) / len(per_turn_diversity) if per_turn_diversity else 0.0,
        'diversity_trend': float(slope)
    }


def calculate_vocabulary_overlap(memory_state: dict, agent_ids: List[str]) -> Dict[str, Any]:
    """
    Calculate vocabulary overlap between agents.
    
    Returns:
        Dictionary with:
        - pairwise_overlap: Dict of agent pair -> Jaccard similarity
        - avg_overlap: Average overlap across all pairs
        - unique_terms_per_agent: Dict of agent -> number of unique terms
    """
    write_history = memory_state.get('write_history', [])
    
    # Collect vocabulary per agent
    agent_vocab = defaultdict(set)
    for write in write_history:
        agent_id = write.get('agent_id', 'unknown')
        content = write.get('content', '')
        terms = _extract_terms(content)
        agent_vocab[agent_id].update(terms)
    
    # Calculate pairwise overlap
    pairwise_overlap = {}
    overlaps = []
    
    for i, agent_i in enumerate(agent_ids):
        for agent_j in agent_ids[i + 1:]:
            vocab_i = agent_vocab.get(agent_i, set())
            vocab_j = agent_vocab.get(agent_j, set())
            
            if vocab_i or vocab_j:
                jaccard = len(vocab_i & vocab_j) / len(vocab_i | vocab_j)
            else:
                jaccard = 0.0
            
            pair_key = f"{agent_i}_vs_{agent_j}"
            pairwise_overlap[pair_key] = jaccard
            overlaps.append(jaccard)
    
    # Count unique terms per agent (terms only that agent uses)
    all_terms = set()
    for vocab in agent_vocab.values():
        all_terms.update(vocab)
    
    unique_terms = {}
    for agent_id in agent_ids:
        other_terms = set()
        for other_id, vocab in agent_vocab.items():
            if other_id != agent_id:
                other_terms.update(vocab)
        
        unique = agent_vocab.get(agent_id, set()) - other_terms
        unique_terms[agent_id] = len(unique)
    
    return {
        'pairwise_overlap': pairwise_overlap,
        'avg_overlap': sum(overlaps) / len(overlaps) if overlaps else 0.0,
        'unique_terms_per_agent': unique_terms,
        'total_shared_terms': len(set.intersection(*agent_vocab.values())) if agent_vocab else 0
    }


def calculate_information_gain(turn_results: List[dict], memory_state: dict) -> Dict[str, Any]:
    """
    Calculate information gain per turn.
    
    Measures how much NEW information is added each turn vs redundant info.
    
    Returns:
        Dictionary with:
        - per_turn_new_info: List of new information ratios per turn
        - total_unique_facts: Total unique pieces of information
        - redundancy_rate: Percentage of redundant writes
    """
    write_history = memory_state.get('write_history', [])
    
    seen_terms = set()
    per_turn_new_info = []
    total_new = 0
    total_redundant = 0
    
    # Group by turn
    writes_by_turn = defaultdict(list)
    for write in write_history:
        turn = write.get('turn', 0)
        writes_by_turn[turn].append(write)
    
    for turn in sorted(writes_by_turn.keys()):
        turn_terms = set()
        for write in writes_by_turn[turn]:
            content = write.get('content', '')
            terms = _extract_terms(content)
            turn_terms.update(terms)
        
        new_terms = turn_terms - seen_terms
        if turn_terms:
            new_ratio = len(new_terms) / len(turn_terms)
            total_new += len(new_terms)
            total_redundant += len(turn_terms) - len(new_terms)
        else:
            new_ratio = 0.0
        
        per_turn_new_info.append(new_ratio)
        seen_terms.update(turn_terms)
    
    total_writes = total_new + total_redundant
    
    return {
        'per_turn_new_info': per_turn_new_info,
        'total_unique_facts': len(seen_terms),
        'redundancy_rate': total_redundant / total_writes if total_writes > 0 else 0.0,
        'avg_new_info_rate': sum(per_turn_new_info) / len(per_turn_new_info) if per_turn_new_info else 0.0
    }


def _extract_terms(text: str) -> Set[str]:
    """Extract meaningful terms from text for comparison."""
    # Convert to lowercase and extract words
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    
    # Filter out very common words (stopwords)
    stopwords = {
        'the', 'and', 'for', 'that', 'this', 'with', 'are', 'was', 'were',
        'will', 'have', 'has', 'had', 'been', 'being', 'can', 'could',
        'would', 'should', 'may', 'might', 'must', 'shall', 'not', 'but',
        'from', 'they', 'their', 'them', 'there', 'then', 'than', 'when',
        'where', 'which', 'what', 'who', 'how', 'why', 'all', 'each',
        'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such',
        'only', 'own', 'same', 'into', 'over', 'just', 'also', 'now',
        'after', 'before', 'here', 'any', 'one', 'two', 'about'
    }
    
    return set(word for word in words if word not in stopwords)


def calculate_all_convergence_metrics(
    memory_state: dict, 
    turn_results: List[dict],
    agent_ids: List[str]
) -> Dict[str, Any]:
    """Calculate all convergence and diversity metrics."""
    return {
        'memory_convergence': calculate_memory_convergence(memory_state, turn_results),
        'response_diversity': calculate_response_diversity(turn_results),
        'vocabulary_overlap': calculate_vocabulary_overlap(memory_state, agent_ids),
        'information_gain': calculate_information_gain(turn_results, memory_state)
    }
