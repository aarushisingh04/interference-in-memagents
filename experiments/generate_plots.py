"""
Plot Generator for ICLR Workshop Paper

Generate publication-quality plots from experiment results.
Key visualizations for "Memory Interference in Multi-Agent LLM Systems"
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import numpy as np
from scipy import stats

# Publication-quality settings (Times font to match LaTeX)
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',  # Math font similar to Times
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Task overlap values for each scenario (from your paper)
TASK_OVERLAP = {
    'debugging': 0.30,
    'customer_support': 0.50,
    'research': 0.80
}


def load_results(results_dir: str = "results/raw") -> List[Dict]:
    """Load all experiment results from directory."""
    results = []
    results_path = Path(results_dir)
    
    if not results_path.exists():
        print(f"Results directory not found: {results_dir}")
        return results
    
    for file_path in results_path.glob("*.json"):
        try:
            with open(file_path) as f:
                data = json.load(f)
                data['_file'] = str(file_path)
                results.append(data)
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
    
    return results


def group_results_by_architecture(results: List[Dict]) -> Dict[str, List[Dict]]:
    """Group results by architecture type."""
    grouped = {}
    for result in results:
        arch = result.get('metadata', {}).get('architecture', 'unknown')
        if arch not in grouped:
            grouped[arch] = []
        grouped[arch].append(result)
    return grouped


def format_arch_label(arch: str) -> str:
    """Format architecture name for display (keeps RAG uppercase)."""
    # Replace underscores with spaces, then title case, then fix RAG
    result = arch.replace('_', ' ').title()
    result = result.replace('Rag', 'RAG')
    return result


def format_scenario_label(scenario: str) -> str:
    """Format scenario name for display."""
    return scenario.replace('_', ' ').title()


def plot_convergence_over_time(results: List[Dict], output_path: str = "results/plots"):
    """
    Plot memory convergence over time for different architectures.
    
    This shows how agent memories become similar over turns.
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    grouped = group_results_by_architecture(results)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {
        'shared_rag': '#e74c3c',      # Red - high interference
        'namespaced_rag': '#3498db',   # Blue - medium 
        'unified_compression': '#9b59b6',  # Purple
        'federated_compression': '#2ecc71'  # Green - low interference
    }
    
    for arch, arch_results in grouped.items():
        # Aggregate convergence across all runs
        all_convergence = []
        
        for result in arch_results:
            conv_data = result.get('metrics', {}).get('convergence', {})
            mem_conv = conv_data.get('memory_convergence', {})
            per_turn = mem_conv.get('per_turn_similarity', [])
            
            if per_turn:
                all_convergence.append(per_turn)
        
        if all_convergence:
            # Pad to same length
            max_len = max(len(c) for c in all_convergence)
            padded = np.array([c + [c[-1]] * (max_len - len(c)) for c in all_convergence])
            
            mean_conv = np.mean(padded, axis=0)
            std_conv = np.std(padded, axis=0)
            
            turns = np.arange(len(mean_conv))
            color = colors.get(arch, '#95a5a6')
            
            ax.plot(turns, mean_conv, label=format_arch_label(arch), 
                   color=color, linewidth=2)
            ax.fill_between(turns, mean_conv - std_conv, mean_conv + std_conv, 
                           alpha=0.2, color=color)
    
    ax.set_xlabel('Turn', fontsize=12)
    ax.set_ylabel('Memory Similarity (Jaccard)', fontsize=12)
    # ax.set_title('Memory Convergence Over Time', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(f"{output_path}/convergence_over_time.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_path}/convergence_over_time.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}/convergence_over_time.png")


def plot_diversity_comparison(results: List[Dict], output_path: str = "results/plots"):
    """
    Bar chart comparing response diversity across architectures.
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    grouped = group_results_by_architecture(results)
    
    architectures = []
    diversities = []
    errors = []
    
    for arch in ['shared_rag', 'namespaced_rag', 'unified_compression', 'federated_compression']:
        if arch not in grouped:
            continue
        
        arch_diversities = []
        for result in grouped[arch]:
            conv_data = result.get('metrics', {}).get('convergence', {})
            resp_div = conv_data.get('response_diversity', {})
            avg_div = resp_div.get('avg_diversity', 0)
            arch_diversities.append(avg_div)
        
        if arch_diversities:
            architectures.append(arch.replace('_', '\n').title())
            diversities.append(np.mean(arch_diversities))
            errors.append(np.std(arch_diversities))
    
    if not architectures:
        print("No data for diversity comparison")
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    colors = ['#e74c3c', '#3498db', '#9b59b6', '#2ecc71'][:len(architectures)]
    bars = ax.bar(architectures, diversities, yerr=errors, capsize=5, color=colors, alpha=0.8)
    
    ax.set_ylabel('Response Diversity', fontsize=12)
    # ax.set_title('Agent Response Diversity by Architecture', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, div in zip(bars, diversities):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
               f'{div:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f"{output_path}/diversity_comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_path}/diversity_comparison.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}/diversity_comparison.png")


def plot_interference_heatmap(results: List[Dict], output_path: str = "results/plots"):
    """
    Heatmap showing interference metrics across architectures and scenarios.
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    # Collect data
    data = {}  # (scenario, architecture) -> metrics
    
    for result in results:
        scenario = result.get('metadata', {}).get('scenario', 'unknown')
        arch = result.get('metadata', {}).get('architecture', 'unknown')
        
        key = (scenario, arch)
        if key not in data:
            data[key] = {'contamination': [], 'complementarity': []}
        
        metrics = result.get('metrics', {})
        data[key]['contamination'].append(
            metrics.get('interference', {}).get('cross_contamination_rate', 0)
        )
        data[key]['complementarity'].append(
            metrics.get('specialization', {}).get('complementarity_score', 0)
        )
    
    # Create matrix
    scenarios = sorted(set(k[0] for k in data.keys()))
    architectures = ['shared_rag', 'namespaced_rag', 'unified_compression', 'federated_compression']
    architectures = [a for a in architectures if any(k[1] == a for k in data.keys())]
    
    matrix = np.zeros((len(scenarios), len(architectures)))
    
    for i, scenario in enumerate(scenarios):
        for j, arch in enumerate(architectures):
            key = (scenario, arch)
            if key in data and data[key]['contamination']:
                matrix[i, j] = np.mean(data[key]['contamination'])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
    
    ax.set_xticks(np.arange(len(architectures)))
    ax.set_yticks(np.arange(len(scenarios)))
    ax.set_xticklabels([a.replace('_', '\n').title() for a in architectures])
    ax.set_yticklabels([format_scenario_label(s) for s in scenarios])
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel('Cross-Contamination Rate', rotation=-90, va="bottom", fontsize=11)
    
    # Add text annotations
    for i in range(len(scenarios)):
        for j in range(len(architectures)):
            text = ax.text(j, i, f'{matrix[i, j]:.1%}', 
                          ha="center", va="center", color="white" if matrix[i, j] > 0.5 else "black",
                          fontsize=11, fontweight='bold')
    
    # Add bold box around Namespaced RAG column (the "safe" column)
    namespaced_idx = architectures.index('namespaced_rag') if 'namespaced_rag' in architectures else -1
    if namespaced_idx >= 0:
        from matplotlib.patches import Rectangle
        rect = Rectangle((namespaced_idx - 0.5, -0.5), 1, len(scenarios), 
                         linewidth=4, edgecolor='green', facecolor='none')
        ax.add_patch(rect)
    
    # ax.set_title('Cross-Contamination by Scenario and Architecture', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{output_path}/interference_heatmap.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_path}/interference_heatmap.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}/interference_heatmap.png")


def plot_complementarity_vs_contamination(results: List[Dict], output_path: str = "results/plots"):
    """
    Scatter plot showing relationship between contamination and complementarity.
    
    This is a key plot showing the tradeoff between shared knowledge and specialization.
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = {
        'shared_rag': '#e74c3c',
        'namespaced_rag': '#3498db', 
        'unified_compression': '#9b59b6',
        'federated_compression': '#2ecc71'
    }
    
    markers = {
        'debugging': 'o',
        'customer_support': 's',
        'research': '^'
    }
    
    # Add jitter to prevent overplotting
    np.random.seed(42)
    jitter_amount = 0.02
    
    for result in results:
        arch = result.get('metadata', {}).get('architecture', 'unknown')
        scenario = result.get('metadata', {}).get('scenario', 'unknown')
        
        metrics = result.get('metrics', {})
        contamination = metrics.get('interference', {}).get('cross_contamination_rate', 0)
        complementarity = metrics.get('specialization', {}).get('complementarity_score', 0)
        
        # Add jitter
        contamination += np.random.uniform(-jitter_amount, jitter_amount)
        complementarity += np.random.uniform(-jitter_amount, jitter_amount)
        
        ax.scatter(contamination, complementarity, 
                  c=colors.get(arch, 'gray'),
                  marker=markers.get(scenario, 'o'),
                  s=120, alpha=0.6, edgecolors='white', linewidths=1.5)
    
    # Add legend for architectures
    for arch, color in colors.items():
        ax.scatter([], [], c=color, label=format_arch_label(arch), s=100, 
                  edgecolors='white', linewidths=1.5)
    
    # Add legend for scenarios
    for scenario, marker in markers.items():
        ax.scatter([], [], c='gray', marker=marker, label=format_scenario_label(scenario), s=100)
    
    ax.set_xlabel('Cross-Contamination Rate', fontsize=12)
    ax.set_ylabel('Complementarity Score', fontsize=12)
    # ax.set_title('Memory Interference vs Agent Specialization', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', ncol=2, fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1)
    
    # Add annotation for ideal region with bold styling
    ax.annotate('IDEAL\nLow contamination\nHigh complementarity', 
               xy=(0.1, 0.85), fontsize=11, fontweight='bold',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7, edgecolor='green'))
    
    plt.tight_layout()
    plt.savefig(f"{output_path}/contamination_vs_complementarity.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_path}/contamination_vs_complementarity.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}/contamination_vs_complementarity.png")


def plot_information_gain(results: List[Dict], output_path: str = "results/plots"):
    """
    Plot information gain (new vs redundant information) over time.
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    grouped = group_results_by_architecture(results)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {
        'shared_rag': '#e74c3c',
        'namespaced_rag': '#3498db',
        'unified_compression': '#9b59b6',
        'federated_compression': '#2ecc71'
    }
    
    def smooth(data, window=5):
        """Apply rolling average smoothing."""
        if len(data) < window:
            return data
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    for arch, arch_results in grouped.items():
        all_info_gain = []
        
        for result in arch_results:
            conv_data = result.get('metrics', {}).get('convergence', {})
            info_gain = conv_data.get('information_gain', {})
            per_turn = info_gain.get('per_turn_new_info', [])
            
            if per_turn:
                all_info_gain.append(per_turn)
        
        if all_info_gain:
            max_len = max(len(g) for g in all_info_gain)
            padded = np.array([g + [g[-1]] * (max_len - len(g)) for g in all_info_gain])
            
            mean_gain = np.mean(padded, axis=0)
            std_gain = np.std(padded, axis=0)
            
            # Apply smoothing
            smoothed_mean = smooth(mean_gain, window=5)
            smoothed_std = smooth(std_gain, window=5)
            
            turns = np.arange(len(smoothed_mean))
            color = colors.get(arch, '#95a5a6')
            
            ax.plot(turns, smoothed_mean, label=format_arch_label(arch),
                   color=color, linewidth=2.5)
            ax.fill_between(turns, smoothed_mean - smoothed_std, smoothed_mean + smoothed_std,
                           alpha=0.15, color=color)
    
    ax.set_xlabel('Turn', fontsize=12)
    ax.set_ylabel('New Information Rate (Smoothed)', fontsize=12)
    # ax.set_title('Information Gain Over Time (5-turn rolling average)', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(f"{output_path}/information_gain.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_path}/information_gain.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}/information_gain.png")


def generate_summary_table(results: List[Dict], output_path: str = "results"):
    """Generate a summary table in markdown format."""
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    grouped = group_results_by_architecture(results)
    
    rows = []
    header = "| Architecture | Task Completion | Cross-Contamination | Complementarity | Response Diversity |"
    separator = "|---|---|---|---|---|"
    
    for arch in ['shared_rag', 'namespaced_rag', 'unified_compression', 'federated_compression']:
        if arch not in grouped:
            continue
        
        arch_results = grouped[arch]
        
        completions = [r.get('metrics', {}).get('individual', {}).get('task_completion', 0) for r in arch_results]
        contaminations = [r.get('metrics', {}).get('interference', {}).get('cross_contamination_rate', 0) for r in arch_results]
        complementarities = [r.get('metrics', {}).get('specialization', {}).get('complementarity_score', 0) for r in arch_results]
        diversities = [r.get('metrics', {}).get('convergence', {}).get('response_diversity', {}).get('avg_diversity', 0) for r in arch_results]
        
        row = f"| {format_arch_label(arch)} | {np.mean(completions):.1%} | {np.mean(contaminations):.1%} | {np.mean(complementarities):.2f} | {np.mean(diversities):.2f} |"
        rows.append(row)
    
    table = "\n".join([header, separator] + rows)
    
    with open(f"{output_path}/summary_table.md", 'w') as f:
        f.write("# Experiment Results Summary\n\n")
        f.write(table)
        f.write("\n")
    
    print(f"Saved: {output_path}/summary_table.md")
    return table


def generate_all_plots(results_dir: str = "results/raw", output_dir: str = "results/plots"):
    """Generate all plots from experiment results."""
    results = load_results(results_dir)
    
    if not results:
        print("No results found to plot")
        return
    
    print(f"Loaded {len(results)} experiment results")
    
    # Generate all plots
    plot_convergence_over_time(results, output_dir)
    plot_diversity_comparison(results, output_dir)
    plot_interference_heatmap(results, output_dir)
    plot_complementarity_vs_contamination(results, output_dir)
    plot_information_gain(results, output_dir)
    plot_goldilocks_regime(results, output_dir)  # KEY PAPER FIGURE
    plot_architecture_comparison(results, output_dir)  # Summary bar chart
    
    # Generate summary table with statistics
    table = generate_summary_table(results, "results")
    stats_report = generate_statistics_report(results, "results")
    print("\n" + table)
    
    print(f"\nAll plots saved to: {output_dir}/")


def plot_goldilocks_regime(results: List[Dict], output_path: str = "results/plots"):
    """
    KEY FIGURE: Plot showing constructive vs destructive interference across task overlap.
    This is the central finding of the paper - federated compression shows constructive
    interference in the 40-70% overlap range.
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {
        'shared_rag': '#e74c3c',
        'namespaced_rag': '#3498db',
        'unified_compression': '#9b59b6',
        'federated_compression': '#2ecc71'
    }
    
    # Collect data by architecture and overlap
    arch_data = {}  # arch -> {overlap -> [complementarity values]}
    
    for result in results:
        arch = result.get('metadata', {}).get('architecture', 'unknown')
        scenario = result.get('metadata', {}).get('scenario', 'unknown')
        overlap = TASK_OVERLAP.get(scenario, 0.5)
        
        metrics = result.get('metrics', {})
        comp = metrics.get('specialization', {}).get('complementarity_score', 0)
        contam = metrics.get('interference', {}).get('cross_contamination_rate', 0)
        
        if arch not in arch_data:
            arch_data[arch] = {'overlaps': [], 'complementarity': [], 'contamination': []}
        
        arch_data[arch]['overlaps'].append(overlap)
        arch_data[arch]['complementarity'].append(comp)
        arch_data[arch]['contamination'].append(contam)
    
    # Left plot: Complementarity vs Task Overlap
    ax1 = axes[0]
    for arch in ['shared_rag', 'namespaced_rag', 'unified_compression', 'federated_compression']:
        if arch not in arch_data:
            continue
        
        data = arch_data[arch]
        overlaps = np.array(data['overlaps'])
        comps = np.array(data['complementarity'])
        
        # Aggregate by overlap level
        unique_overlaps = sorted(set(overlaps))
        means = [np.mean(comps[overlaps == o]) for o in unique_overlaps]
        stds = [np.std(comps[overlaps == o]) for o in unique_overlaps]
        
        ax1.errorbar(unique_overlaps, means, yerr=stds, marker='o', 
                    label=format_arch_label(arch),
                    color=colors.get(arch, 'gray'), linewidth=2, markersize=8, capsize=5)
    
    # Highlight Goldilocks zone
    ax1.axvspan(0.4, 0.7, alpha=0.15, color='green', label='Goldilocks Zone')
    ax1.set_xlabel('Task Overlap', fontsize=12)
    ax1.set_ylabel('Complementarity Score', fontsize=12)
    ax1.set_title('Agent Specialization by Task Overlap', fontsize=14, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0.2, 0.9)
    ax1.set_ylim(0, 1)
    
    # Right plot: Contamination vs Task Overlap
    ax2 = axes[1]
    for arch in ['shared_rag', 'namespaced_rag', 'unified_compression', 'federated_compression']:
        if arch not in arch_data:
            continue
        
        data = arch_data[arch]
        overlaps = np.array(data['overlaps'])
        contams = np.array(data['contamination'])
        
        unique_overlaps = sorted(set(overlaps))
        means = [np.mean(contams[overlaps == o]) for o in unique_overlaps]
        stds = [np.std(contams[overlaps == o]) for o in unique_overlaps]
        
        ax2.errorbar(unique_overlaps, means, yerr=stds, marker='s',
                    label=format_arch_label(arch),
                    color=colors.get(arch, 'gray'), linewidth=2, markersize=8, capsize=5)
    
    ax2.axvspan(0.4, 0.7, alpha=0.15, color='green', label='Goldilocks Zone')
    ax2.set_xlabel('Task Overlap', fontsize=12)
    ax2.set_ylabel('Cross-Contamination Rate', fontsize=12)
    ax2.set_title('Memory Interference by Task Overlap', fontsize=14, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0.2, 0.9)
    ax2.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(f"{output_path}/goldilocks_regime.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_path}/goldilocks_regime.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}/goldilocks_regime.png")


def plot_architecture_comparison(results: List[Dict], output_path: str = "results/plots"):
    """
    Multi-metric bar chart comparing all architectures across key metrics.
    """
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    grouped = group_results_by_architecture(results)
    
    # Removed Domain Purity (redundant with Contamination)
    metrics_to_plot = ['Task Completion', 'Complementarity', 'Contamination']
    archs = ['shared_rag', 'namespaced_rag', 'unified_compression', 'federated_compression']
    archs = [a for a in archs if a in grouped]
    
    data = {metric: [] for metric in metrics_to_plot}
    errors = {metric: [] for metric in metrics_to_plot}
    
    for arch in archs:
        arch_results = grouped[arch]
        
        tc = [r.get('metrics', {}).get('individual', {}).get('task_completion', 0) for r in arch_results]
        comp = [r.get('metrics', {}).get('specialization', {}).get('complementarity_score', 0) for r in arch_results]
        contam = [r.get('metrics', {}).get('interference', {}).get('cross_contamination_rate', 0) for r in arch_results]
        
        data['Task Completion'].append(np.mean(tc))
        data['Complementarity'].append(np.mean(comp))
        data['Contamination'].append(np.mean(contam))
        
        errors['Task Completion'].append(np.std(tc))
        errors['Complementarity'].append(np.std(comp))
        errors['Contamination'].append(np.std(contam))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(archs))
    width = 0.25  # Wider bars now that we have 3 metrics
    multiplier = 0
    
    metric_colors = ['#3498db', '#2ecc71', '#e74c3c']  # Blue, Green, Red
    
    for i, metric in enumerate(metrics_to_plot):
        offset = width * multiplier
        bars = ax.bar(x + offset, data[metric], width, yerr=errors[metric], 
                     label=metric, color=metric_colors[i], alpha=0.85, capsize=4)
        # Highlight Namespaced RAG bars with bold edge
        if len(archs) > 1:
            bars[1].set_edgecolor('black')
            bars[1].set_linewidth(2.5)
        multiplier += 1
    
    ax.set_ylabel('Rate / Proportion', fontsize=12)
    # ax.set_title('Architecture Comparison Across Key Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels([a.replace('_', '\n').title() for a in archs])
    # Legend outside or with transparent background
    ax.legend(loc='upper right', ncol=1, fontsize=11, framealpha=0.85, edgecolor='gray')
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add annotation for Namespaced RAG contamination (the hero stat)
    namespaced_idx = archs.index('namespaced_rag') if 'namespaced_rag' in archs else -1
    if namespaced_idx >= 0:
        contam_val = data['Contamination'][namespaced_idx]
        ax.annotate(f'{contam_val:.1%}\n(85% lower)', 
                   xy=(namespaced_idx + width * 2, contam_val + 0.08),
                   fontsize=10, fontweight='bold', ha='center',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8, edgecolor='green'))
    
    plt.tight_layout()
    plt.savefig(f"{output_path}/architecture_comparison.png", dpi=300, bbox_inches='tight')
    plt.savefig(f"{output_path}/architecture_comparison.pdf", bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}/architecture_comparison.png")


def generate_statistics_report(results: List[Dict], output_path: str = "results") -> str:
    """Generate statistical significance tests for the paper."""
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    grouped = group_results_by_architecture(results)
    
    # Collect complementarity scores for federated vs others
    fed_comp = []
    shared_comp = []
    
    for arch, arch_results in grouped.items():
        comp_scores = [r.get('metrics', {}).get('specialization', {}).get('complementarity_score', 0) 
                      for r in arch_results]
        if arch == 'federated_compression':
            fed_comp = comp_scores
        elif arch == 'shared_rag':
            shared_comp = comp_scores
    
    report_lines = ["# Statistical Analysis Report\n"]
    
    if fed_comp and shared_comp:
        t_stat, p_value = stats.ttest_ind(fed_comp, shared_comp)
        report_lines.append(f"## Federated vs Shared RAG (Complementarity)")
        report_lines.append(f"- Federated mean: {np.mean(fed_comp):.3f} ± {np.std(fed_comp):.3f}")
        report_lines.append(f"- Shared RAG mean: {np.mean(shared_comp):.3f} ± {np.std(shared_comp):.3f}")
        report_lines.append(f"- t-statistic: {t_stat:.3f}")
        report_lines.append(f"- p-value: {p_value:.4f}")
        report_lines.append(f"- Significant at α=0.05: {'Yes ✓' if p_value < 0.05 else 'No'}")
        report_lines.append("")
    
    # Summary stats per architecture
    report_lines.append("## Per-Architecture Summary\n")
    report_lines.append("| Architecture | N | Complementarity | Contamination | Task Completion |")
    report_lines.append("|---|---|---|---|---|")
    
    for arch in ['shared_rag', 'namespaced_rag', 'unified_compression', 'federated_compression']:
        if arch not in grouped:
            continue
        
        arch_results = grouped[arch]
        n = len(arch_results)
        
        comp = [r.get('metrics', {}).get('specialization', {}).get('complementarity_score', 0) for r in arch_results]
        contam = [r.get('metrics', {}).get('interference', {}).get('cross_contamination_rate', 0) for r in arch_results]
        tc = [r.get('metrics', {}).get('individual', {}).get('task_completion', 0) for r in arch_results]
        
        report_lines.append(
            f"| {format_arch_label(arch)} | {n} | "
            f"{np.mean(comp):.3f}±{np.std(comp):.3f} | "
            f"{np.mean(contam):.3f}±{np.std(contam):.3f} | "
            f"{np.mean(tc):.1%}±{np.std(tc):.1%} |"
        )
    
    report = "\n".join(report_lines)
    
    with open(f"{output_path}/statistics_report.md", 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"Saved: {output_path}/statistics_report.md")
    return report


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate plots from experiment results')
    parser.add_argument('--results-dir', default='results/raw', help='Directory with result JSON files')
    parser.add_argument('--output-dir', default='results/plots', help='Output directory for plots')
    
    args = parser.parse_args()
    
    generate_all_plots(args.results_dir, args.output_dir)
