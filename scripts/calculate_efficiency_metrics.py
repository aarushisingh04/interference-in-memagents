import json
import os
import glob
import numpy as np

def calculate_token_count(text):
    """Approximate token count (1.3 tokens per word)"""
    if not text:
        return 0
    return int(len(text.split()) * 1.3)

def analyze_efficiency():
    results_dir = "results/raw"
    files = glob.glob(os.path.join(results_dir, "*.json"))
    
    metrics = {
        "shared_rag": {"tokens": [], "latency": [], "privacy": [], "total_queries": 0},
        "namespaced_rag": {"tokens": [], "latency": [], "privacy": [], "total_queries": 0},
        "unified_compression": {"tokens": [], "latency": [], "privacy": [], "total_queries": 0},
        "federated_compression": {"tokens": [], "latency": [], "privacy": [], "total_queries": 0}
    }
    
    print(f"Analyzing {len(files)} result files...")
    
    for file_path in files:
        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON: {file_path}")
                continue
                
        meta = data.get("metadata", {})
        arch = meta.get("architecture")
        
        if arch not in metrics:
            continue
            
        # Latency calculation (approximate per query)
        total_duration = meta.get("duration_seconds", 0)
        num_turns = meta.get("num_turns", 50)
        
        # Get retrieval stats
        turn_results = data.get("result", {}).get("turn_results", [])
        
        total_retrievals = 0
        file_privacy_violations = 0
        file_wasted_tokens = 0
        
        for turn in turn_results:
            # Check for retrieval logs in agent_actions or top-level turn structure
            # Based on inspection, logs might be in agent_actions or separate lookups
            # The inspection showed 'agent_actions' having 'response_length' but not detailed retrieval logs
            # But earlier inspection of research_shared_rag showed 'retrieved_contents' at the end of file
            # Let's handle both structures
            
            # Helper to process a retrieval event
            def process_retrieval(source_agent, sources, contents):
                nonlocal file_privacy_violations, file_wasted_tokens, total_retrievals
                total_retrievals += 1
                
                # Check each retrieved item
                for src_id, content in zip(sources, contents):
                    # In shared/namespaced, usually 5 items per retrieval
                    if src_id != source_agent:
                        file_privacy_violations += 1
                        file_wasted_tokens += calculate_token_count(content)
            
            # Check top-level turn structure (standard for some runs)
            if "agent_id" in turn and "sources" in turn:
                 process_retrieval(turn["agent_id"], turn["sources"], turn["retrieved_contents"])
                 
            # Also check if turns are lists of actions
            if isinstance(turn, dict) and "agent_actions" in turn:
                 # Some formats might have retrieval inside action, but our inspection 
                 # showed the retrieval logs were separate entries in the list for research scenario
                 # Let's iterate through the list items which might correspond to retrieval events
                 pass # The previous file inspection showed retrieval events as objects in the turn_results list
        
        for item in turn_results:
            # Check for standard retrieval structure (common in research scenario)
            if "query" in item and "sources" in item:
                process_retrieval(item["agent_id"], item["sources"], item["retrieved_contents"])
            # Check for retrieval within agent actions (if available)
            elif "agent_actions" in item:
                for action in item["agent_actions"]:
                    if isinstance(action, dict) and "sources" in action:
                        process_retrieval(action.get("agent_id", "unknown"), action["sources"], action.get("retrieved_contents", []))

        if total_retrievals > 0:
            avg_latency = total_duration / total_retrievals
            metrics[arch]["latency"].append(avg_latency)
            metrics[arch]["tokens"].append(file_wasted_tokens / total_retrievals)
            metrics[arch]["privacy"].append(file_privacy_violations)
            metrics[arch]["total_queries"] += total_retrievals

    # Print Report
    print("\n--- Systems Engineering Metrics ---")
    print(f"{'Architecture':<25} | {'Latency (s)':<12} | {'Wasted Tokens/Q':<15} | {'Privacy Violations':<18}")
    print("-" * 75)
    
    for arch, data in metrics.items():
        if not data["latency"]:
            continue
            
        avg_lat = np.mean(data["latency"]) if data["latency"] else 0
        avg_waste = np.mean(data["tokens"]) if data["tokens"] else 0
        total_priv = sum(data["privacy"])
        
        print(f"{arch:<25} | {avg_lat:<12.2f} | {avg_waste:<15.1f} | {total_priv:<18}")

if __name__ == "__main__":
    analyze_efficiency()
