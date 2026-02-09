"""
Batch Experiment Runner with API Key Rotation

Run multiple experiments across scenarios/architectures with:
- API key rotation across 3 Groq keys
- Rate limiting (2 sec delay between requests)
- Automatic retry on failures
- Progress saving/resumption
"""

import os
import json
import time
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import traceback

from src.scenarios.debugging import DebuggingScenario
from src.scenarios.customer_support import CustomerSupportScenario
from src.scenarios.research import ResearchScenario
from src.scenarios.single_agent_baseline import SingleAgentBaseline
from src.architectures.shared_rag import SharedRAG
from src.architectures.namespaced_rag import NamespacedRAG
from src.architectures.unified_compression import UnifiedCompression
from src.architectures.federated_compression import FederatedCompression
from src.metrics import calculate_all_metrics


# API Keys - Rotate to avoid rate limits
api_keys_str = os.getenv("GROQ_API_KEYS", "")
if api_keys_str:
    GROQ_API_KEYS = [k.strip() for k in api_keys_str.split(",") if k.strip()]
else:
    # Fallback to single key
    single_key = os.getenv("GROQ_API_KEY")
    GROQ_API_KEYS = [single_key] if single_key else []

if not GROQ_API_KEYS:
    print("⚠️ WARNING: No GROQ_API_KEY or GROQ_API_KEYS found in environment variables.")

# Configuration
SCENARIOS = {
    'customer_support': {
        'class': CustomerSupportScenario,
        'default_turns': 30,
        'overlap': 0.50
    },
    'debugging': {
        'class': DebuggingScenario, 
        'default_turns': 30,
        'overlap': 0.30
    },
    'research': {
        'class': ResearchScenario,
        'default_turns': 30,
        'overlap': 0.80
    },
    'single_agent_baseline': {
        'class': SingleAgentBaseline,
        'default_turns': 30,
        'overlap': 0.0,
        'is_baseline': True
    }
}

ARCHITECTURES = {
    'shared_rag': SharedRAG,
    'namespaced_rag': NamespacedRAG,
    'unified_compression': UnifiedCompression,
    'federated_compression': FederatedCompression
}


class APIKeyRotator:
    """Rotate between multiple API keys to maximize throughput"""
    
    def __init__(self, keys: List[str]):
        self.keys = keys
        self.current_idx = 0
        self.call_counts = {key: 0 for key in keys}
        self.last_used = {key: 0 for key in keys}
        
    def get_next_key(self) -> str:
        """Get the next API key (round-robin)"""
        key = self.keys[self.current_idx]
        self.current_idx = (self.current_idx + 1) % len(self.keys)
        self.call_counts[key] += 1
        self.last_used[key] = time.time()
        return key
    
    def get_stats(self) -> Dict[str, int]:
        """Get usage stats"""
        return self.call_counts.copy()


class BatchExperimentRunner:
    """
    Run batch experiments with rate limiting and error handling.
    """
    
    def __init__(
        self,
        output_dir: str = "results/raw",
        progress_file: str = "results/progress.json",
        rate_limit_delay: float = 2.0,
        max_retries: int = 3,
        use_deep_metrics: bool = False,
        llm_judge_provider: str = 'groq'
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.progress_file = Path(progress_file)
        self.progress = self._load_progress()
        
        self.rate_limit_delay = rate_limit_delay
        self.max_retries = max_retries
        
        self.use_deep_metrics = use_deep_metrics
        self.llm_judge_provider = llm_judge_provider
        self.llm_evaluator = None
        if self.use_deep_metrics:
            print(f"🧠 Deep Metrics ENABLED: Initializing LLM Evaluator ({self.llm_judge_provider})...")
            from src.metrics.llm_evaluator import LLMMetricEvaluator
            self.llm_evaluator = LLMMetricEvaluator(provider=self.llm_judge_provider)
        
        self.results = []
        
    def _load_progress(self) -> Dict[str, Any]:
        """Load progress from file"""
        if self.progress_file.exists():
            with open(self.progress_file) as f:
                return json.load(f)
        return {'completed': [], 'failed': []}
    
    def _save_progress(self):
        """Save progress to file"""
        self.progress_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.progress_file, 'w') as f:
            json.dump(self.progress, f, indent=2)
    
    def _get_experiment_id(
        self, 
        scenario: str, 
        architecture: str, 
        run_id: int
    ) -> str:
        """Generate unique experiment ID"""
        return f"{scenario}_{architecture}_run{run_id}"
    
    def _is_completed(self, experiment_id: str) -> bool:
        """Check if experiment was already completed"""
        return experiment_id in self.progress['completed']
    
    def run_single_experiment(
        self,
        scenario_name: str,
        architecture_name: str,
        num_turns: int,
        run_id: int
    ) -> Optional[Dict[str, Any]]:
        """
        Run a single experiment with retry logic.
        """
        experiment_id = self._get_experiment_id(scenario_name, architecture_name, run_id)
        
        if self._is_completed(experiment_id):
            print(f"  ⏭️  Skipping {experiment_id} (already completed)")
            return None
        
        print(f"\n{'='*60}")
        print(f"🧪 Running: {experiment_id}")
        print(f"   Scenario: {scenario_name}, Arch: {architecture_name}, Run: {run_id}")
        print(f"{'='*60}")
        
        for attempt in range(self.max_retries):
            try:
                # Set up architecture config
                arch_config = {
                    'embedding_provider': 'local',
                    'reconciliation_frequency': 5  # More frequent reconciliation
                }
                
                # Set up scenario config
                scenario_config = {
                    'num_turns': num_turns,
                    'llm_provider': 'gemini',
                    'use_llm_judge': False  # Disable LLM judge (faster)
                }
                
                # Initialize
                architecture = ARCHITECTURES[architecture_name](arch_config)
                scenario_class = SCENARIOS[scenario_name]['class']
                scenario = scenario_class(scenario_config)
                
                # Run experiment
                start_time = datetime.now()
                result = scenario.run(architecture)
                end_time = datetime.now()
                duration = (end_time - start_time).total_seconds()
                
                # Calculate metrics
                metrics = calculate_all_metrics(result, architecture, llm_evaluator=self.llm_evaluator)
                
                # Prepare output
                output = {
                    'metadata': {
                        'scenario': scenario_name,
                        'architecture': architecture_name,
                        'run_id': run_id,
                        'experiment_id': experiment_id,
                        'timestamp': datetime.now().isoformat(),
                        'duration_seconds': duration,
                        'num_turns': result.get('num_turns', num_turns)
                    },
                    'result': result,
                    'metrics': metrics,
                    'memory_state': architecture.get_state()
                }
                
                # Save result
                output_path = self.output_dir / f"{experiment_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                with open(output_path, 'w') as f:
                    json.dump(output, f, indent=2, default=str)
                
                # Update progress
                self.progress['completed'].append(experiment_id)
                self._save_progress()
                
                # Print summary
                print(f"\n✅ Completed {experiment_id}")
                print(f"   Duration: {duration:.1f}s")
                print(f"   Task Completion: {metrics['individual']['task_completion']:.1%}")
                print(f"   Cross-Contamination: {metrics['interference']['cross_contamination_rate']:.1%}")
                if 'specialization' in metrics:
                    print(f"   Domain Purity: {metrics['specialization'].get('avg_domain_purity', 0):.1%}")
                    print(f"   Complementarity: {metrics['specialization'].get('complementarity_score', 0):.2f}")
                
                # Rate limiting
                print(f"   Waiting {self.rate_limit_delay}s before next experiment...")
                time.sleep(self.rate_limit_delay)
                
                return output
                
            except Exception as e:
                print(f"\n❌ Attempt {attempt + 1}/{self.max_retries} failed: {e}")
                traceback.print_exc()
                
                if attempt < self.max_retries - 1:
                    wait_time = (attempt + 1) * 5  # Exponential backoff
                    print(f"   Waiting {wait_time}s before retry...")
                    time.sleep(wait_time)
        
        # All retries failed
        self.progress['failed'].append({
            'experiment_id': experiment_id,
            'timestamp': datetime.now().isoformat()
        })
        self._save_progress()
        print(f"\n💀 Failed permanently: {experiment_id}")
        return None
    
    def run_batch(
        self,
        scenarios: List[str],
        architectures: List[str],
        num_runs: int = 3,
        num_turns: int = 30
    ) -> List[Dict[str, Any]]:
        """
        Run a batch of experiments.
        """
        total = len(scenarios) * len(architectures) * num_runs
        completed = 0
        skipped = 0
        failed = 0
        
        print(f"\n{'='*60}")
        print(f"🚀 BATCH EXPERIMENT RUN")
        print(f"   Scenarios: {scenarios}")
        print(f"   Architectures: {architectures}")
        print(f"   Runs per config: {num_runs}")
        print(f"   Turns per run: {num_turns}")
        print(f"   Total experiments: {total}")
        print(f"{'='*60}\n")
        
        start_time = datetime.now()
        
        for scenario in scenarios:
            for arch in architectures:
                for run_id in range(num_runs):
                    exp_id = self._get_experiment_id(scenario, arch, run_id)
                    
                    if self._is_completed(exp_id):
                        skipped += 1
                        continue
                    
                    result = self.run_single_experiment(
                        scenario_name=scenario,
                        architecture_name=arch,
                        num_turns=num_turns,
                        run_id=run_id
                    )
                    
                    if result:
                        self.results.append(result)
                        completed += 1
                    else:
                        failed += 1
                    
                    # Progress update
                    done = completed + skipped + failed
                    print(f"\n📊 Progress: {done}/{total} ({done/total*100:.0f}%)")
                    print(f"   Completed: {completed}, Skipped: {skipped}, Failed: {failed}")
        
        end_time = datetime.now()
        total_duration = (end_time - start_time).total_seconds()
        
        print(f"\n{'='*60}")
        print(f"🏁 BATCH COMPLETE")
        print(f"   Total time: {total_duration/60:.1f} minutes")
        print(f"   Completed: {completed}")
        print(f"   Skipped (previously done): {skipped}")
        print(f"   Failed: {failed}")
        print(f"{'='*60}\n")
        
        return self.results


def main():
    parser = argparse.ArgumentParser(description='Run batch experiments')
    parser.add_argument('--scenarios', nargs='+', 
                       default=['customer_support'],
                       choices=list(SCENARIOS.keys()),
                       help='Scenarios to run')
    parser.add_argument('--architectures', nargs='+',
                       default=list(ARCHITECTURES.keys()),
                       choices=list(ARCHITECTURES.keys()),
                       help='Architectures to test')
    parser.add_argument('--runs', type=int, default=3,
                       help='Number of runs per configuration')
    parser.add_argument('--turns', type=int, default=30,
                       help='Number of turns per experiment')
    parser.add_argument('--output-dir', default='results/raw',
                       help='Output directory for results')
    parser.add_argument('--rate-limit', type=float, default=2.0,
                       help='Delay between experiments (seconds)')
    parser.add_argument('--use-deep-metrics', action='store_true',
                       help='Enable expensive LLM-based metrics (purity/relevance)')
    parser.add_argument('--llm-judge-provider', default='gemini',
                       help='Provider for deep metrics (groq/gemini)')
    
    args = parser.parse_args()
    
    runner = BatchExperimentRunner(
        output_dir=args.output_dir,
        rate_limit_delay=args.rate_limit,
        use_deep_metrics=args.use_deep_metrics,
        llm_judge_provider=args.llm_judge_provider
    )
    
    results = runner.run_batch(
        scenarios=args.scenarios,
        architectures=args.architectures,
        num_runs=args.runs,
        num_turns=args.turns
    )
    
    print(f"\n✨ Saved {len(results)} experiment results to {args.output_dir}/")


if __name__ == '__main__':
    main()
