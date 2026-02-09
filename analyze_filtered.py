import json
from pathlib import Path
from collections import defaultdict
import statistics

results_dir = Path('results/raw')
filtered_files = sorted(results_dir.glob('*filtered*.json'))

# Group by scenario and run_id, taking the latest file for each
by_scenario_run = defaultdict(list)
for f in filtered_files:
    parts = f.stem.split('_')
    scenario = parts[0] if parts[0] != 'customer' else 'customer_support'
    run_match = [p for p in parts if p.startswith('run')]
    if run_match:
        run_id = run_match[0]
        by_scenario_run[(scenario, run_id)].append(f)

# Take latest file for each scenario/run
latest_files = []
for key, files in by_scenario_run.items():
    latest_files.append(max(files, key=lambda x: x.stat().st_mtime))

print('=' * 70)
print('FILTERED SHARED RAG RESULTS SUMMARY')
print('=' * 70)

scenario_metrics = defaultdict(list)
all_task = []
all_contam = []
all_compl = []

print(f"{'Scenario':<20} {'Run':<5} {'Task':<8} {'Contam':<8} {'Compl':<6}")
print("-" * 60)

for f in sorted(latest_files):
    with open(f) as fp:
        data = json.load(fp)
    
    scenario = data['metadata']['scenario']
    run_id = data['metadata']['run_id']
    task_comp = data['metrics']['individual']['task_completion']
    contam = data['metrics']['interference']['cross_contamination_rate']
    compl = data['metrics']['specialization'].get('complementarity_score', 0)
    
    scenario_metrics[scenario].append({
        'task': task_comp,
        'contam': contam,
        'compl': compl
    })
    
    # Store aggregated metrics
    all_task.append(task_comp)
    all_contam.append(contam)
    all_compl.append(compl)
    
    print(f"{scenario:<20} {run_id:<5} {task_comp:.1%}    {contam:.1%}    {compl:.2f}")

print("-" * 60)
print("\nAGGREGATED METRICS BY SCENARIO:")
for scenario, metrics in sorted(scenario_metrics.items()):
    avg_task = statistics.mean(m['task'] for m in metrics)
    avg_contam = statistics.mean(m['contam'] for m in metrics)
    avg_compl = statistics.mean(m['compl'] for m in metrics)
    print(f"{scenario:<20}: Task={avg_task:.1%} Contam={avg_contam:.1%} Compl={avg_compl:.2f} (n={len(metrics)})")

print("\nOVERALL METRICS (Across all scenarios):")
print(f"Task Completion:     {statistics.mean(all_task):.1%} +/- {statistics.stdev(all_task):.1%}")
print(f"Cross-Contamination: {statistics.mean(all_contam):.1%} +/- {statistics.stdev(all_contam):.1%}")
print(f"Complementarity:     {statistics.mean(all_compl):.2f} +/- {statistics.stdev(all_compl):.2f}")
