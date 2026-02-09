"""
Run Analysis

Analyze experiment results and generate statistics.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any
import statistics


def load_results(results_dir: str) -> List[Dict[str, Any]]:
    """Load all experiment results from directory"""
    results = []
    raw_dir = Path(results_dir) / 'raw'
    
    if not raw_dir.exists():
        print(f"Warning: {raw_dir} does not exist")
        return results
    
    for file in raw_dir.glob('*.json'):
        try:
            with open(file) as f:
                data = json.load(f)
                results.append(data)
        except Exception as e:
            print(f"Error loading {file}: {e}")
    
    return results


def group_by_config(results: List[Dict]) -> Dict[str, List[Dict]]:
    """Group results by scenario-architecture configuration"""
    grouped = {}
    
    for result in results:
        meta = result.get('metadata', {})
        key = f"{meta.get('scenario', 'unknown')}_{meta.get('architecture', 'unknown')}"
        
        if key not in grouped:
            grouped[key] = []
        grouped[key].append(result)
    
    return grouped


def calculate_aggregate_metrics(results: List[Dict]) -> Dict[str, Any]:
    """Calculate aggregate metrics across multiple runs"""
    if not results:
        return {}
    
    metrics_list = [r.get('metrics', {}) for r in results]
    
    # Collect values for each metric
    task_completions = []
    cross_contaminations = []
    domain_purities = []
    complementarities = []
    
    for m in metrics_list:
        individual = m.get('individual', {})
        interference = m.get('interference', {})
        specialization = m.get('specialization', {})
        
        if 'task_completion' in individual:
            task_completions.append(individual['task_completion'])
        if 'cross_contamination_rate' in interference:
            cross_contaminations.append(interference['cross_contamination_rate'])
        if 'avg_domain_purity' in specialization:
            domain_purities.append(specialization['avg_domain_purity'])
        if 'complementarity_score' in specialization:
            complementarities.append(specialization['complementarity_score'])
    
    def safe_stats(values: List[float]) -> Dict[str, float]:
        if not values:
            return {'mean': 0, 'std': 0, 'min': 0, 'max': 0}
        return {
            'mean': statistics.mean(values),
            'std': statistics.stdev(values) if len(values) > 1 else 0,
            'min': min(values),
            'max': max(values)
        }
    
    return {
        'n_runs': len(results),
        'task_completion': safe_stats(task_completions),
        'cross_contamination': safe_stats(cross_contaminations),
        'domain_purity': safe_stats(domain_purities),
        'complementarity': safe_stats(complementarities)
    }


def compare_architectures(grouped: Dict[str, List[Dict]]) -> Dict[str, Any]:
    """Compare architectures across scenarios"""
    comparisons = {}
    
    # Get unique scenarios and architectures
    scenarios = set()
    architectures = set()
    
    for key in grouped.keys():
        parts = key.rsplit('_', 1)
        if len(parts) == 2:
            # Handle architecture names with underscores
            for arch in ['shared_rag', 'namespaced_rag', 'unified_compression', 'federated_compression']:
                if key.endswith(arch):
                    scenario = key[:-len(arch)-1]
                    scenarios.add(scenario)
                    architectures.add(arch)
                    break
    
    # Compare by scenario
    for scenario in scenarios:
        comparisons[scenario] = {}
        
        for arch in architectures:
            key = f"{scenario}_{arch}"
            if key in grouped:
                agg = calculate_aggregate_metrics(grouped[key])
                comparisons[scenario][arch] = agg
    
    return comparisons


def calculate_interference_by_overlap(grouped: Dict[str, List[Dict]]) -> Dict[str, Any]:
    """Analyze interference patterns by task overlap level"""
    overlap_levels = {
        'debugging': 0.30,  # Low overlap
        'customer_support': 0.50,  # Medium overlap
        'research': 0.80  # High overlap
    }
    
    interference_by_overlap = {}
    
    for key, results in grouped.items():
        for scenario, overlap in overlap_levels.items():
            if scenario in key:
                if overlap not in interference_by_overlap:
                    interference_by_overlap[overlap] = {}
                
                arch = key.replace(f"{scenario}_", "")
                agg = calculate_aggregate_metrics(results)
                
                if arch not in interference_by_overlap[overlap]:
                    interference_by_overlap[overlap][arch] = agg
                break
    
    return interference_by_overlap


def generate_summary_report(
    grouped: Dict[str, List[Dict]],
    output_path: str
):
    """Generate comprehensive summary report"""
    report = {
        'total_experiments': sum(len(v) for v in grouped.values()),
        'configurations': list(grouped.keys()),
        'per_configuration': {},
        'architecture_comparison': compare_architectures(grouped),
        'interference_by_overlap': calculate_interference_by_overlap(grouped)
    }
    
    # Per-configuration aggregates
    for key, results in grouped.items():
        report['per_configuration'][key] = calculate_aggregate_metrics(results)
    
    # Save report
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    return report


def print_summary(report: Dict[str, Any]):
    """Print formatted summary to console"""
    print("\n" + "="*70)
    print("EXPERIMENT ANALYSIS SUMMARY")
    print("="*70)
    
    print(f"\nTotal experiments analyzed: {report['total_experiments']}")
    print(f"Configurations: {len(report['configurations'])}")
    
    # Print by scenario
    print("\n" + "-"*70)
    print("RESULTS BY SCENARIO & ARCHITECTURE")
    print("-"*70)
    
    arch_comparison = report.get('architecture_comparison', {})
    
    for scenario, archs in arch_comparison.items():
        print(f"\n{scenario.upper()}:")
        print(f"{'Architecture':<25} {'Task Completion':<18} {'Cross-Contamination':<20} {'Domain Purity':<15}")
        print("-"*70)
        
        for arch, metrics in archs.items():
            tc = metrics.get('task_completion', {})
            cc = metrics.get('cross_contamination', {})
            dp = metrics.get('domain_purity', {})
            
            tc_str = f"{tc.get('mean', 0):.1%} ± {tc.get('std', 0):.1%}"
            cc_str = f"{cc.get('mean', 0):.1%} ± {cc.get('std', 0):.1%}"
            dp_str = f"{dp.get('mean', 0):.1%} ± {dp.get('std', 0):.1%}"
            
            print(f"{arch:<25} {tc_str:<18} {cc_str:<20} {dp_str:<15}")
    
    # Key findings
    print("\n" + "-"*70)
    print("KEY FINDINGS")
    print("-"*70)
    
    # Find best architecture per scenario
    for scenario, archs in arch_comparison.items():
        best_arch = None
        best_completion = 0
        
        for arch, metrics in archs.items():
            tc = metrics.get('task_completion', {}).get('mean', 0)
            if tc > best_completion:
                best_completion = tc
                best_arch = arch
        
        if best_arch:
            print(f"{scenario}: Best architecture = {best_arch} ({best_completion:.1%} completion)")
    
    print("\n" + "="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Analyze experiment results')
    parser.add_argument('--results-dir', default='results',
                       help='Directory containing results')
    parser.add_argument('--output', default='results/analysis_summary.json',
                       help='Output path for summary')
    
    args = parser.parse_args()
    
    # Load results
    print(f"Loading results from {args.results_dir}...")
    results = load_results(args.results_dir)
    
    if not results:
        print("No results found!")
        return
    
    print(f"Loaded {len(results)} experiment results")
    
    # Group by configuration
    grouped = group_by_config(results)
    print(f"Found {len(grouped)} unique configurations")
    
    # Generate report
    print(f"\nGenerating analysis report...")
    report = generate_summary_report(grouped, args.output)
    
    print(f"Report saved to: {args.output}")
    
    # Print summary
    print_summary(report)


if __name__ == '__main__':
    main()
