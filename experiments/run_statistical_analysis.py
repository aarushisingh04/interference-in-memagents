"""
Statistical Analysis for Multi-Agent Memory Interference Experiments

Generates significance tests, effect sizes, and summary statistics.
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
from scipy import stats
from collections import defaultdict


def load_results(results_dir: str = "results/raw") -> List[Dict]:
    """Load all experiment results."""
    results = []
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"Results directory not found: {results_dir}")
        return results
    
    for file_path in results_path.glob("*.json"):
        try:
            with open(file_path) as f:
                results.append(json.load(f))
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    return results


def group_by_architecture(results: List[Dict]) -> Dict[str, List[Dict]]:
    """Group results by architecture."""
    grouped = defaultdict(list)
    for r in results:
        arch = r.get('metadata', {}).get('architecture', 'unknown')
        grouped[arch].append(r)
    return dict(grouped)


def group_by_scenario(results: List[Dict]) -> Dict[str, List[Dict]]:
    """Group results by scenario."""
    grouped = defaultdict(list)
    for r in results:
        scenario = r.get('metadata', {}).get('scenario', 'unknown')
        grouped[scenario].append(r)
    return dict(grouped)


def extract_metric(results: List[Dict], metric_path: str) -> List[float]:
    """Extract a metric from results using dot-notation path."""
    values = []
    for r in results:
        obj = r
        for key in metric_path.split('.'):
            if isinstance(obj, dict):
                obj = obj.get(key, {})
            else:
                obj = None
                break
        if isinstance(obj, (int, float)):
            values.append(float(obj))
    return values


def cohens_d(group1: List[float], group2: List[float]) -> float:
    """Calculate Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    
    var1 = np.var(group1, ddof=1)
    var2 = np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return 0.0
    
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def interpret_cohens_d(d: float) -> str:
    """Interpret Cohen's d effect size."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def pairwise_comparisons(
    grouped: Dict[str, List[Dict]], 
    metric_path: str,
    alpha: float = 0.05
) -> List[Dict]:
    """Perform pairwise t-tests between architectures."""
    comparisons = []
    architectures = list(grouped.keys())
    
    for i, arch1 in enumerate(architectures):
        for arch2 in architectures[i+1:]:
            values1 = extract_metric(grouped[arch1], metric_path)
            values2 = extract_metric(grouped[arch2], metric_path)
            
            if len(values1) < 2 or len(values2) < 2:
                continue
            
            # Independent samples t-test
            t_stat, p_value = stats.ttest_ind(values1, values2)
            
            # Effect size
            d = cohens_d(values1, values2)
            
            comparisons.append({
                'comparison': f"{arch1} vs {arch2}",
                'arch1': arch1,
                'arch2': arch2,
                'mean1': np.mean(values1),
                'std1': np.std(values1),
                'mean2': np.mean(values2),
                'std2': np.std(values2),
                'n1': len(values1),
                'n2': len(values2),
                't_statistic': t_stat,
                'p_value': p_value,
                'significant': p_value < alpha,
                'cohens_d': d,
                'effect_size': interpret_cohens_d(d)
            })
    
    return comparisons


def summary_statistics(grouped: Dict[str, List[Dict]], metric_path: str) -> Dict[str, Dict]:
    """Calculate summary statistics per group."""
    summary = {}
    for group, results in grouped.items():
        values = extract_metric(results, metric_path)
        if values:
            summary[group] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'median': np.median(values),
                'min': np.min(values),
                'max': np.max(values),
                'n': len(values),
                'ci_95': stats.sem(values) * 1.96 if len(values) > 1 else 0
            }
    return summary


def run_statistical_analysis(results_dir: str = "results/raw", output_dir: str = "results") -> Dict:
    """Run complete statistical analysis."""
    results = load_results(results_dir)
    
    if not results:
        print("No results to analyze")
        return {}
    
    print(f"Loaded {len(results)} experiment results")
    
    grouped_by_arch = group_by_architecture(results)
    grouped_by_scenario = group_by_scenario(results)
    
    # Key metrics to analyze
    metrics = [
        ('metrics.individual.task_completion', 'Task Completion'),
        ('metrics.interference.cross_contamination_rate', 'Cross-Contamination'),
        ('metrics.specialization.complementarity_score', 'Complementarity'),
        ('metrics.specialization.avg_domain_purity', 'Domain Purity'),
        ('metrics.convergence.response_diversity.avg_diversity', 'Response Diversity')
    ]
    
    analysis = {
        'total_experiments': len(results),
        'architectures': list(grouped_by_arch.keys()),
        'scenarios': list(grouped_by_scenario.keys()),
        'metrics': {}
    }
    
    print("\nAnalyzing metrics...")
    
    for metric_path, metric_name in metrics:
        # Summary statistics by architecture
        summary = summary_statistics(grouped_by_arch, metric_path)
        
        # Pairwise comparisons
        comparisons = pairwise_comparisons(grouped_by_arch, metric_path)
        
        analysis['metrics'][metric_name] = {
            'path': metric_path,
            'summary': summary,
            'pairwise_comparisons': comparisons
        }
    
    # Baseline comparison if available
    if 'baseline' in grouped_by_scenario:
        print(f"\n{'='*70}")
        print("BASELINE COMPARISON")
        print("="*70)
        
        baseline_results = grouped_by_scenario['baseline']
        other_results = [r for r in results if r.get('metadata', {}).get('scenario') != 'baseline']
        
        baseline_completion = extract_metric(baseline_results, 'metrics.individual.task_completion')
        other_completion = extract_metric(other_results, 'metrics.individual.task_completion')
        
        if baseline_completion and other_completion:
            baseline_mean = np.mean(baseline_completion)
            other_mean = np.mean(other_completion)
            improvement = ((other_mean - baseline_mean) / baseline_mean) * 100 if baseline_mean > 0 else 0
            
            t_stat, p_value = stats.ttest_ind(other_completion, baseline_completion)
            d = cohens_d(other_completion, baseline_completion)
            
            print(f"\nBaseline Task Completion: {baseline_mean:.1%}")
            print(f"Multi-Agent Average: {other_mean:.1%}")
            print(f"Improvement: {improvement:+.1f}%")
            print(f"Statistical Significance: p={p_value:.4f}, d={d:.2f} ({interpret_cohens_d(d)})")
            
            analysis['baseline_comparison'] = {
                'baseline_mean': baseline_mean,
                'multiagent_mean': other_mean,
                'improvement_percent': improvement,
                'p_value': p_value,
                'cohens_d': d,
                'effect_size': interpret_cohens_d(d)
            }
    
    # Save analysis
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_path = f"{output_dir}/statistical_analysis.json"
    
    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, (np.floating, float)):
            if np.isnan(obj):
                return None  # JSON doesn't support NaN
            return float(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(i) for i in obj]
        return obj
    
    with open(output_path, 'w') as f:
        json.dump(convert_to_serializable(analysis), f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Analysis saved to: {output_path}")
    print("="*70)
    
    # Generate markdown report
    generate_markdown_report(analysis, output_dir)
    
    return analysis


def generate_markdown_report(analysis: Dict, output_dir: str):
    """Generate a markdown report for the paper."""
    report = ["# Statistical Analysis Report\n"]
    report.append(f"**Total Experiments:** {analysis.get('total_experiments', 0)}\n")
    report.append(f"**Architectures:** {', '.join(analysis.get('architectures', []))}\n")
    report.append(f"**Scenarios:** {', '.join(analysis.get('scenarios', []))}\n")
    
    report.append("\n## Summary Statistics\n")
    
    for metric_name, metric_data in analysis.get('metrics', {}).items():
        report.append(f"\n### {metric_name}\n")
        report.append("| Architecture | Mean | Std Dev | 95% CI | n |")
        report.append("|---|---|---|---|---|")
        
        for arch, stats_dict in metric_data.get('summary', {}).items():
            report.append(
                f"| {arch.replace('_', ' ').title()} | "
                f"{stats_dict['mean']:.3f} | "
                f"{stats_dict['std']:.3f} | "
                f"±{stats_dict['ci_95']:.3f} | "
                f"{stats_dict['n']} |"
            )
        
        # Significant comparisons
        significant = [c for c in metric_data.get('pairwise_comparisons', []) if c['significant']]
        if significant:
            report.append(f"\n**Significant Differences (p < 0.05):**")
            for comp in significant:
                report.append(f"- {comp['comparison']}: p={comp['p_value']:.4f}, Cohen's d={comp['cohens_d']:.2f} ({comp['effect_size']})")
    
    # Baseline comparison
    if 'baseline_comparison' in analysis:
        bc = analysis['baseline_comparison']
        report.append("\n## Baseline Comparison\n")
        report.append(f"- **Single Agent Baseline:** {bc['baseline_mean']:.1%} task completion")
        report.append(f"- **Multi-Agent Average:** {bc['multiagent_mean']:.1%} task completion")
        report.append(f"- **Improvement:** {bc['improvement_percent']:+.1f}%")
        report.append(f"- **Statistical Significance:** p={bc['p_value']:.4f}")
        report.append(f"- **Effect Size:** Cohen's d={bc['cohens_d']:.2f} ({bc['effect_size']})")
    
    # Write report
    report_path = f"{output_dir}/statistical_report.md"
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))
    
    print(f"Markdown report saved to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run statistical analysis on experiment results')
    parser.add_argument('--results-dir', default='results/raw', help='Directory with result JSON files')
    parser.add_argument('--output-dir', default='results', help='Output directory for analysis')
    
    args = parser.parse_args()
    
    run_statistical_analysis(args.results_dir, args.output_dir)
