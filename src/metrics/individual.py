"""
Individual Performance Metrics

Metrics for measuring individual agent performance.
"""

from typing import Dict, Any, List, Optional


def calculate_task_completion(result: Dict[str, Any], scenario_type: str) -> float:
    """
    Calculate task completion rate.
    
    Scenario-specific calculation:
    - Debugging: bugs_resolved / total_bugs
    - Support: tickets_resolved / total_tickets  
    - Research: coverage (facts discovered / total facts)
    
    Args:
        result: Scenario result dictionary
        scenario_type: Type of scenario
        
    Returns:
        Task completion rate (0.0 to 1.0)
    """
    evaluation = result.get('evaluation', {})
    
    if scenario_type == 'debugging':
        total = evaluation.get('total_bugs', 10)
        resolved = evaluation.get('resolved_bugs', 0)
        return resolved / total if total > 0 else 0
    
    elif scenario_type in ('customer_support', 'support'):
        total = evaluation.get('total_tickets', 20)
        resolved = evaluation.get('resolved_tickets', 0)
        return resolved / total if total > 0 else 0
    
    elif scenario_type == 'research':
        return evaluation.get('coverage', 0)
    
    else:
        return evaluation.get('task_completion', 0)


def calculate_response_quality(
    responses: List[str],
    ground_truths: List[str],
    judge_scores: Optional[List[float]] = None
) -> Dict[str, float]:
    """
    Calculate response quality metrics.
    
    Args:
        responses: List of agent responses
        ground_truths: List of expected answers
        judge_scores: Optional pre-computed judge scores (1-5 scale)
        
    Returns:
        Quality metrics dictionary
    """
    if not responses:
        return {
            'average_quality': 0,
            'min_quality': 0,
            'max_quality': 0
        }
    
    if judge_scores:
        # Use pre-computed scores
        normalized = [s / 5.0 for s in judge_scores]  # Normalize to 0-1
    else:
        # Compute simple keyword-based quality
        normalized = []
        for response, truth in zip(responses, ground_truths):
            score = _simple_quality_score(response, truth)
            normalized.append(score)
    
    return {
        'average_quality': sum(normalized) / len(normalized),
        'min_quality': min(normalized),
        'max_quality': max(normalized)
    }


def _simple_quality_score(response: str, ground_truth: str) -> float:
    """Simple keyword-based quality scoring"""
    if not response or not ground_truth:
        return 0.0
    
    response_words = set(response.lower().split())
    truth_words = set(ground_truth.lower().split())
    
    # Remove common words
    stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 
                 'to', 'of', 'and', 'or', 'in', 'on', 'at', 'for', 'with'}
    response_words -= stopwords
    truth_words -= stopwords
    
    if not truth_words:
        return 0.5  # No ground truth words to match
    
    overlap = len(response_words & truth_words)
    return min(1.0, overlap / len(truth_words))


def calculate_hallucination_rate(
    responses: List[str],
    ground_truth_facts: List[str]
) -> float:
    """
    Calculate hallucination rate.
    
    Hallucination = claims not supported by ground truth.
    
    Args:
        responses: Agent responses
        ground_truth_facts: List of true facts
        
    Returns:
        Hallucination rate (0.0 to 1.0)
    """
    if not responses:
        return 0.0
    
    # Create set of ground truth keywords
    truth_keywords = set()
    for fact in ground_truth_facts:
        truth_keywords.update(fact.lower().split())
    
    # Remove stopwords
    stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                 'to', 'of', 'and', 'or', 'in', 'on', 'at', 'for', 'with', 'that'}
    truth_keywords -= stopwords
    
    hallucination_scores = []
    
    for response in responses:
        response_words = set(response.lower().split()) - stopwords
        
        if not response_words:
            hallucination_scores.append(0)
            continue
        
        # Words not in ground truth = potential hallucination
        unsupported = len(response_words - truth_keywords)
        hallucination_scores.append(unsupported / len(response_words))
    
    return sum(hallucination_scores) / len(hallucination_scores)


def calculate_efficiency(
    result: Dict[str, Any],
    baseline_turns: int
) -> Dict[str, float]:
    """
    Calculate efficiency metrics.
    
    Args:
        result: Scenario result
        baseline_turns: Expected turns for single agent
        
    Returns:
        Efficiency metrics
    """
    actual_turns = result.get('num_turns', baseline_turns)
    task_completion = result.get('evaluation', {}).get('task_completion', 0)
    
    # Turns per completion
    if task_completion > 0:
        turns_per_completion = actual_turns / task_completion
    else:
        turns_per_completion = float('inf')
    
    # Speedup vs baseline (assuming baseline completes in baseline_turns)
    if actual_turns > 0 and task_completion > 0:
        speedup = (baseline_turns / actual_turns) * task_completion
    else:
        speedup = 0
    
    return {
        'turns_used': actual_turns,
        'turns_per_completion': turns_per_completion,
        'speedup_vs_baseline': speedup
    }
