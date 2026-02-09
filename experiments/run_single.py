"""
Run Single Experiment

Execute a single experiment configuration.
"""

import os
import json
import argparse
from datetime import datetime
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

from src.scenarios.debugging import DebuggingScenario
from src.scenarios.customer_support import CustomerSupportScenario
from src.scenarios.research import ResearchScenario
from src.scenarios.single_agent_baseline import SingleAgentBaseline
from src.architectures.shared_rag import SharedRAG
from src.architectures.namespaced_rag import NamespacedRAG
from src.architectures.unified_compression import UnifiedCompression
from src.architectures.federated_compression import FederatedCompression
from src.architectures.filtered_shared_rag import FilteredSharedRAG
from src.metrics import calculate_all_metrics


def get_scenario(scenario_name: str, config: dict):
    """Get scenario instance"""
    scenarios = {
        'debugging': DebuggingScenario,
        'customer_support': CustomerSupportScenario,
        'support': CustomerSupportScenario,  # alias
        'research': ResearchScenario,
        'baseline': SingleAgentBaseline,
        'single_agent_baseline': SingleAgentBaseline  # alias
    }
    
    if scenario_name not in scenarios:
        raise ValueError(f"Unknown scenario: {scenario_name}")
    
    return scenarios[scenario_name](config)


def get_architecture(architecture_name: str, config: dict):
    """Get architecture instance"""
    architectures = {
        'shared_rag': SharedRAG,
        'namespaced_rag': NamespacedRAG,
        'unified_compression': UnifiedCompression,
        'unified': UnifiedCompression,  # alias
        'federated_compression': FederatedCompression,
        'federated': FederatedCompression,  # alias
        'filtered_shared_rag': FilteredSharedRAG,
        'filtered': FilteredSharedRAG  # alias
    }
    
    if architecture_name not in architectures:
        raise ValueError(f"Unknown architecture: {architecture_name}")
    
    return architectures[architecture_name](config)


def run_experiment(
    scenario_name: str,
    architecture_name: str,
    num_turns: int = None,
    config_path: str = None,
    output_path: str = None,
    run_id: int = 0,
    llm_provider: str = 'groq',
    embedding_provider: str = 'local',
    use_deep_metrics: bool = False
):
    """
    Run a single experiment.
    
    Args:
        scenario_name: Name of scenario
        architecture_name: Name of architecture
        num_turns: Number of turns to run
        config_path: Path to config file
        output_path: Path to save results
        run_id: Run ID for multiple runs
    
    Returns:
        Results dictionary
    """
    print(f"\n{'='*60}")
    print(f"Running Experiment")
    print(f"Scenario: {scenario_name}")
    print(f"Architecture: {architecture_name}")
    print(f"Run: {run_id}")
    print(f"{'='*60}\n")
    
    # Load configs
    arch_config = {}
    scenario_config = {}
    
    if config_path:
        with open(config_path) as f:
            full_config = json.load(f)
            arch_config = full_config.get('architecture', {})
            scenario_config = full_config.get('scenario', {})
    
    # Override num_turns if specified
    if num_turns:
        scenario_config['num_turns'] = num_turns
        
    # Inject providers
    scenario_config['llm_provider'] = llm_provider
    arch_config['embedding_provider'] = embedding_provider
    
    # Initialize architecture and scenario
    architecture = get_architecture(architecture_name, arch_config)
    scenario = get_scenario(scenario_name, scenario_config)
    
    # Run scenario
    print(f"Starting scenario execution...")
    start_time = datetime.now()
    
    result = scenario.run(architecture)
    
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print(f"\nScenario completed in {duration:.2f} seconds")
    
    # Calculate metrics
    # Calculate metrics
    print(f"Calculating metrics...")
    
    llm_evaluator = None
    if use_deep_metrics:
        from src.metrics.llm_evaluator import LLMMetricEvaluator
        llm_evaluator = LLMMetricEvaluator(provider=llm_provider)
        
    metrics = calculate_all_metrics(result, architecture, llm_evaluator=llm_evaluator)
    
    # Prepare output
    output = {
        'metadata': {
            'scenario': scenario_name,
            'architecture': architecture_name,
            'run_id': run_id,
            'timestamp': datetime.now().isoformat(),
            'duration_seconds': duration,
            'num_turns': result.get('num_turns', 0)
        },
        'result': result,
        'metrics': metrics,
        'memory_state': architecture.get_state()
    }
    
    # Save results
    if output_path:
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"\nResults saved to: {output_path}")
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Experiment Summary")
    print(f"{'='*60}")
    print(f"Task Completion: {metrics['individual']['task_completion']:.1%}")
    print(f"Cross-Contamination: {metrics['interference']['cross_contamination_rate']:.1%}")
    
    if 'specialization' in metrics:
        print(f"Domain Purity: {metrics['specialization'].get('avg_domain_purity', 0):.1%}")
        print(f"Complementarity: {metrics['specialization'].get('complementarity_score', 0):.2f}")
    
    print(f"{'='*60}\n")
    
    return output


def main():
    parser = argparse.ArgumentParser(description='Run single experiment')
    parser.add_argument('--scenario', required=True, 
                       help='Scenario name (debugging/support/research)')
    parser.add_argument('--architecture', required=True,
                       help='Architecture name (shared_rag/namespaced_rag/federated)')
    parser.add_argument('--num-turns', type=int, default=None,
                       help='Number of turns to run')
    parser.add_argument('--config', default=None,
                       help='Path to config file')
    parser.add_argument('--output', default=None,
                       help='Path to save results')
    parser.add_argument('--run-id', type=int, default=0,
                       help='Run ID for multiple runs')
    parser.add_argument('--llm-provider', default='groq',
                       help='LLM provider (groq/gemini/gpt4)')
    parser.add_argument('--embedding-provider', default='local',
                       help='Embedding provider (local/google)')
    parser.add_argument('--use-deep-metrics', action='store_true',
                       help='Enable expensive LLM-based metrics')
    
    args = parser.parse_args()
    
    # Set default output path if not provided
    if not args.output:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"results/raw/{args.scenario}_{args.architecture}_run{args.run_id}_{timestamp}.json"
    
    run_experiment(
        scenario_name=args.scenario,
        architecture_name=args.architecture,
        num_turns=args.num_turns,
        config_path=args.config,
        output_path=args.output,
        run_id=args.run_id,
        llm_provider=args.llm_provider,
        embedding_provider=args.embedding_provider,
        use_deep_metrics=args.use_deep_metrics
    )


if __name__ == '__main__':
    main()