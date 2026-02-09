# Implementation Guide: Multi-Agent Memory Interference

Complete guide for implementing the experimental codebase.

## Table of Contents

1. [Project Setup](#project-setup)
2. [Architecture Implementation Details](#architecture-implementation-details)
3. [Scenario Implementation](#scenario-implementation)
4. [Metrics Calculation](#metrics-calculation)
5. [Running Experiments](#running-experiments)
6. [Analysis & Figures](#analysis--figures)
7. [Troubleshooting](#troubleshooting)

---

## Project Setup

### 1. Clone and Install

```bash
# Clone repository
git clone <your-repo>
cd multiagent-memory-project

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install project in editable mode
pip install -e .
```

### 2. Environment Variables

Create `.env` file in project root:

```bash
# Required
GOOGLE_API_KEY=your_gemini_api_key_here

# Optional (for GPT-4 judging)
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. Verify Setup

```bash
python scripts/verify_setup.py
```

This will check:
- ✓ Python version (>=3.9)
- ✓ All dependencies installed
- ✓ API keys configured
- ✓ Directories created

---

## Architecture Implementation Details

### Shared RAG (src/architectures/shared_rag.py)

**Key Components:**
```python
class SharedRAG(BaseMemory):
    def __init__(self, config):
        # Single ChromaDB collection for all agents
        self.collection = chromadb.create_collection("shared_memories")
    
    def read(self, query, agent_id, top_k=5):
        # Semantic search across ALL memories
        results = self.collection.query(query, n_results=top_k)
        # Returns memories from any agent
    
    def write(self, content, agent_id, domain=None):
        # Add to shared collection with agent_id tag
        self.collection.add(documents=[content], metadatas=[{
            'agent_id': agent_id,
            'domain': domain
        }])
```

**Expected Behavior:**
- High cross-contamination at low overlap (agents retrieve wrong-domain info)
- Retrieval pollution at high overlap (too many similar results)
- Best at medium overlap but still worse than federated

### Namespaced RAG (src/architectures/namespaced_rag.py)

**Key Components:**
```python
class NamespacedRAG(BaseMemory):
    def __init__(self, config):
        # Per-agent collections
        self.collections = {}  # agent_id -> collection
    
    def read(self, query, agent_id, top_k=5):
        # First search own namespace
        own_results = self.collections[agent_id].query(query)
        
        # Optionally search others' namespaces (tracked)
        if allow_cross_namespace:
            other_results = ...  # Search other agents
            self.log_cross_namespace_read(...)
    
    def write(self, content, agent_id):
        # Write only to own namespace
        self.collections[agent_id].add(...)
```

**Expected Behavior:**
- High isolation (92%+ domain purity)
- No collaborative benefit (0% performance change)
- Best at low overlap for clean separation

### Federated Compression (src/architectures/federated_compression.py)

**Key Components:**
```python
class FederatedCompression(BaseMemory):
    def __init__(self, config):
        # Per-agent local schemas
        self.local_schemas = {}  # agent_id -> Schema
        
        # Federated view (merged but preserving differences)
        self.federated_schema = {
            'agent_knowledge': {},  # Per-agent specialized
            'shared_knowledge': {},  # Truly shared
            'conflicts': []         # Flagged differences
        }
    
    def write(self, content, agent_id):
        # Update agent's local schema
        self.local_schemas[agent_id].facts.append(content)
        
        # Trigger reconciliation every N turns
        if should_reconcile():
            self._reconcile()
    
    def _reconcile(self):
        # Merge schemas while preserving differences
        for agent_id, schema in self.local_schemas.items():
            # Keep agent-specific knowledge separate
            self.federated_schema['agent_knowledge'][agent_id] = {...}
        
        # Identify shared concepts (present in multiple agents)
        # Identify conflicts (different values for same concept)
```

**Expected Behavior:**
- 85-90% domain purity at medium overlap
- 0.70-0.75 complementarity score
- +22% performance gain vs baseline
- Clear specialization trajectory (turns 20 → 60)

### Unified Compression (Not shown but similar to Federated)

**Key Difference:**
- Single schema for ALL agents
- Last-write-wins merge strategy
- Schema thrashing due to incompatible updates

---

## Scenario Implementation

### Debugging Scenario

**File:** `src/scenarios/debugging.py`

```python
class DebuggingScenario(BaseScenario):
    def __init__(self, config):
        # Load buggy codebase
        self.bugs = load_bugs()  # 10 bugs, 5 backend, 5 frontend
        
        # Create agents
        self.agents = [
            DebuggingAgent(config={
                'agent_id': 'backend',
                'role': 'Backend debugger',
                'specialization': 'backend'
            }),
            DebuggingAgent(config={
                'agent_id': 'frontend',
                'role': 'Frontend debugger',
                'specialization': 'frontend'
            })
        ]
    
    def run(self, memory, num_turns=50):
        results = {
            'bugs_resolved': [],
            'turns_per_bug': [],
            'cross_contamination_events': []
        }
        
        for turn in range(num_turns):
            # Present bug to both agents
            bug = self.bugs[turn % len(self.bugs)]
            
            for agent in self.agents:
                response = agent.act(bug['description'])
                
                # Check if bug solved
                if is_solved(response, bug['solution']):
                    results['bugs_resolved'].append(bug['id'])
                
                # Track cross-contamination
                if wrong_domain_retrieval(agent, bug):
                    results['cross_contamination_events'].append({
                        'turn': turn,
                        'agent': agent.config.agent_id,
                        'bug_domain': bug['module']
                    })
            
            memory.increment_turn()
        
        return results
```

**Data Format (data/debugging/bugs.json):**
```json
[
  {
    "id": 1,
    "description": "API endpoint /users returns 500 error",
    "module": "backend",
    "solution": "Fix CORS headers in middleware",
    "ground_truth": "Add Access-Control-Allow-Origin header"
  },
  {
    "id": 2,
    "description": "Login button not rendering on homepage",
    "module": "frontend",
    "solution": "Add missing CSS class to button element",
    "ground_truth": "class='btn-primary' was missing"
  }
  // ... 8 more bugs
]
```

### Customer Support Scenario

**File:** `src/scenarios/customer_support.py`

```python
class CustomerSupportScenario(BaseScenario):
    def __init__(self, config):
        # Load tickets
        self.tickets = load_tickets()  # 20 tickets
        
        # Load knowledge bases
        self.technical_kb = load_kb('technical')
        self.billing_kb = load_kb('billing')
        self.shared_kb = load_kb('shared')
        
        # Create agents
        self.agents = [
            SupportAgent(config={
                'agent_id': 'technical',
                'role': 'Technical support specialist',
                'specialization': 'technical',
                'knowledge': self.technical_kb + self.shared_kb
            }),
            SupportAgent(config={
                'agent_id': 'billing',
                'role': 'Billing support specialist',
                'specialization': 'billing',
                'knowledge': self.billing_kb + self.shared_kb
            })
        ]
    
    def run(self, memory, num_turns=80):
        results = {
            'tickets_resolved': [],
            'resolution_accuracy': [],
            'handoffs': []
        }
        
        for ticket in self.tickets:
            # Determine primary agent
            primary = self._assign_ticket(ticket)
            
            # Primary agent handles
            resolution = primary.act(ticket['content'])
            
            # Check if handoff needed (mixed tickets)
            if ticket['category'] == 'mixed':
                secondary = self._get_other_agent(primary)
                additional_info = secondary.act(ticket['content'])
                
                results['handoffs'].append({
                    'ticket_id': ticket['id'],
                    'primary': primary.config.agent_id,
                    'secondary': secondary.config.agent_id,
                    'success': check_handoff_quality(resolution, additional_info)
                })
            
            # Judge resolution quality
            accuracy = judge_with_gpt4(resolution, ticket['ground_truth'])
            results['resolution_accuracy'].append(accuracy)
            
            memory.increment_turn()
        
        return results
```

**Data Format (data/customer_support/tickets.json):**
```json
[
  {
    "id": 1,
    "content": "My WiFi keeps disconnecting every few minutes",
    "category": "technical",
    "ground_truth": "Restart router, check for firmware updates, adjust channel settings"
  },
  {
    "id": 2,
    "content": "I was charged twice for my last invoice",
    "category": "billing",
    "ground_truth": "Verify duplicate charge, issue refund, apply credit to account"
  },
  {
    "id": 3,
    "content": "How do I upgrade to Pro plan and what's the cost?",
    "category": "mixed",
    "ground_truth": "Pro plan is $100/mo, includes 500GB, requires technical setup and billing adjustment"
  }
  // ... 17 more tickets
]
```

### Research Scenario

**File:** `src/scenarios/research.py`

```python
class ResearchScenario(BaseScenario):
    def __init__(self, config):
        self.research_question = "What are the latest advances in transformer architectures?"
        self.ground_truth_facts = load_ground_truth()  # 50+ facts
        
        # Create 3 research agents with different angles
        self.agents = [
            ResearchAgent(config={
                'agent_id': 'efficiency',
                'role': 'Efficiency researcher',
                'specialization': 'efficiency',
                'focus': 'computational efficiency, compression, quantization'
            }),
            ResearchAgent(config={
                'agent_id': 'architecture',
                'role': 'Architecture researcher',
                'specialization': 'architecture',
                'focus': 'novel designs, attention mechanisms, scaling'
            }),
            ResearchAgent(config={
                'agent_id': 'applications',
                'role': 'Applications researcher',
                'specialization': 'applications',
                'focus': 'vision, multimodal, domain-specific'
            })
        ]
    
    def run(self, memory, num_turns=100):
        results = {
            'facts_found': set(),
            'redundant_facts': [],
            'unique_by_agent': {}
        }
        
        for turn in range(num_turns):
            for agent in self.agents:
                # Agent searches and learns
                finding = agent.search_and_learn(self.research_question)
                
                # Extract facts
                facts = extract_facts(finding)
                
                for fact in facts:
                    if fact in results['facts_found']:
                        # Redundancy!
                        results['redundant_facts'].append({
                            'turn': turn,
                            'agent': agent.config.agent_id,
                            'fact': fact
                        })
                    else:
                        results['facts_found'].add(fact)
                        
                        # Track which agent found it
                        if agent.config.agent_id not in results['unique_by_agent']:
                            results['unique_by_agent'][agent.config.agent_id] = []
                        results['unique_by_agent'][agent.config.agent_id].append(fact)
            
            memory.increment_turn()
        
        # Calculate metrics
        results['coverage'] = len(results['facts_found']) / len(self.ground_truth_facts)
        results['redundancy_rate'] = len(results['redundant_facts']) / (turn * len(self.agents))
        
        return results
```

---

## Metrics Calculation

### Individual Performance

**File:** `src/metrics/individual.py`

```python
def calculate_task_completion(result, scenario):
    """
    Task completion rate.
    
    Scenario-specific calculation:
    - Debugging: bugs_resolved / total_bugs
    - Support: avg(resolution_accuracy)
    - Research: coverage
    """
    if scenario == 'debugging':
        return len(result['bugs_resolved']) / 10  # 10 total bugs
    elif scenario == 'support':
        return np.mean(result['resolution_accuracy'])
    elif scenario == 'research':
        return result['coverage']
```

### Interference Metrics

**File:** `src/metrics/interference.py`

```python
def calculate_cross_contamination(memory_state, agents):
    """
    Cross-contamination rate: % of retrievals from wrong domain.
    
    For each agent, count how often they retrieved memories
    from domains outside their specialization.
    """
    contamination_rates = {}
    
    for agent in agents:
        agent_reads = [r for r in memory_state['read_history'] 
                      if r['agent_id'] == agent.config.agent_id]
        
        contaminated = 0
        for read in agent_reads:
            for source_agent_id in read['sources']:
                source_domain = get_agent_domain(source_agent_id)
                if source_domain != agent.config.specialization:
                    contaminated += 1
                    break
        
        contamination_rates[agent.config.agent_id] = (
            contaminated / len(agent_reads) if agent_reads else 0
        )
    
    return {
        'per_agent': contamination_rates,
        'average': np.mean(list(contamination_rates.values()))
    }


def calculate_write_conflicts(memory_state):
    """
    Number of contradictory writes (for compression architectures).
    """
    if 'conflicts' not in memory_state.get('federated_schema', {}):
        return 0
    
    return len(memory_state['federated_schema']['conflicts'])
```

### Specialization Metrics

**File:** `src/metrics/specialization.py`

```python
def calculate_domain_purity(memory_state, agent_id, primary_domain):
    """
    Domain purity: % of agent's memories in primary domain.
    """
    agent_writes = [w for w in memory_state['write_history'] 
                   if w['agent_id'] == agent_id]
    
    if not agent_writes:
        return 0.0
    
    primary_domain_writes = sum(
        1 for w in agent_writes 
        if w.get('domain') == primary_domain
    )
    
    return primary_domain_writes / len(agent_writes)


def calculate_complementarity(memory_state, agent_a, agent_b):
    """
    Complementarity score: 1 - overlap in memory content.
    
    For compression architectures, use schema divergence.
    For RAG architectures, use concept overlap.
    """
    if memory_state['architecture'] == 'federated_compression':
        # Use schema divergence
        schema_a = memory_state['local_schemas'].get(agent_a, {})
        schema_b = memory_state['local_schemas'].get(agent_b, {})
        
        concepts_a = set(schema_a.get('concepts', []))
        concepts_b = set(schema_b.get('concepts', []))
        
        if not concepts_a and not concepts_b:
            return 0.0
        
        overlap = len(concepts_a & concepts_b) / len(concepts_a | concepts_b)
        return 1 - overlap
    
    else:
        # Use write content overlap
        writes_a = [w['content'] for w in memory_state['write_history'] 
                   if w['agent_id'] == agent_a]
        writes_b = [w['content'] for w in memory_state['write_history'] 
                   if w['agent_id'] == agent_b]
        
        # Simple word-level overlap
        words_a = set(' '.join(writes_a).split())
        words_b = set(' '.join(writes_b).split())
        
        if not words_a and not words_b:
            return 0.0
        
        overlap = len(words_a & words_b) / len(words_a | words_b)
        return 1 - overlap
```

---

## Running Experiments

### Quick Test Run

```bash
# Test single configuration
python experiments/run_single.py \
  --scenario debugging \
  --architecture shared_rag \
  --num-turns 10 \
  --output results/test.json

# Check output
cat results/test.json | jq '.metrics.individual.task_completion'
```

### Full Experiment Suite

```bash
# Sequential (safe, slower)
python experiments/run_batch.py

# Parallel (faster, requires more RAM)
python experiments/run_batch.py --parallel --max-workers 4

# Subset for testing
python experiments/run_batch.py \
  --scenarios debugging support \
  --architectures shared_rag federated_compression \
  --runs 3
```

### Monitoring Progress

```bash
# Watch results directory
watch -n 5 'ls -1 results/raw/ | wc -l'

# Check for errors
grep -r "ERROR" results/

# View experiment summary
cat results/batch_summary.json | jq '.success_rate'
```

---

## Analysis & Figures

### Generate Summary Statistics

```bash
python experiments/run_analysis.py \
  --results-dir results/raw \
  --output-dir results/processed
```

This creates:
- `results/processed/summary.json` - Aggregated metrics
- `results/processed/per_scenario/` - Scenario breakdowns
- `results/processed/per_architecture/` - Architecture comparisons

### Generate Paper Figures

```bash
python scripts/generate_figures.py \
  --data results/processed/summary.json \
  --output figures/
```

Creates:
- `figures/performance_vs_overlap.pdf` - Figure 1
- `figures/specialization_heatmap.pdf` - Figure 2

### Example Analysis Script

```python
import json
import pandas as pd
import matplotlib.pyplot as plt

# Load all results
results = []
for file in Path('results/raw').glob('*.json'):
    with open(file) as f:
        results.append(json.load(f))

# Convert to DataFrame
df = pd.DataFrame([
    {
        'scenario': r['metadata']['scenario'],
        'architecture': r['metadata']['architecture'],
        'task_completion': r['metrics']['individual']['task_completion'],
        'cross_contamination': r['metrics']['interference']['cross_contamination_rate'],
        'domain_purity': r['metrics']['specialization'].get('avg_domain_purity', 0),
        'complementarity': r['metrics']['specialization'].get('complementarity_score', 0)
    }
    for r in results
])

# Calculate performance vs baseline (assume baseline = 1.0)
df['performance_vs_baseline'] = (df['task_completion'] - 1.0) / 1.0

# Map scenarios to task overlap
overlap_map = {'debugging': 30, 'customer_support': 50, 'research': 80}
df['task_overlap'] = df['scenario'].map(overlap_map)

# Aggregate by scenario + architecture
agg = df.groupby(['scenario', 'architecture']).agg({
    'performance_vs_baseline': ['mean', 'std'],
    'task_overlap': 'first'
}).reset_index()

# Plot Figure 1
fig, ax = plt.subplots(figsize=(10, 6))

for arch in ['shared_rag', 'namespaced_rag', 'federated_compression']:
    data = agg[agg['architecture'] == arch]
    ax.errorbar(
        data['task_overlap'],
        data[('performance_vs_baseline', 'mean')],
        yerr=data[('performance_vs_baseline', 'std')],
        label=arch,
        marker='o'
    )

ax.set_xlabel('Task Overlap (%)')
ax.set_ylabel('Performance vs Baseline')
ax.legend()
plt.savefig('figures/performance_vs_overlap.pdf')
```

---

## Troubleshooting

### Common Issues

**1. ChromaDB errors**
```bash
# Reset ChromaDB
rm -rf chroma_db/

# Reinstall
pip install --upgrade chromadb
```

**2. API rate limits**
```bash
# Add delays between experiments
# In run_batch.py, add:
import time
time.sleep(2)  # Between experiments
```

**3. Out of memory**
```bash
# Reduce parallel workers
python experiments/run_batch.py --max-workers 2

# Or run sequentially
python experiments/run_batch.py
```

**4. Import errors**
```bash
# Reinstall in editable mode
pip install -e .

# Verify installation
python -c "from src.architectures import SharedRAG; print('OK')"
```

### Debug Mode

Add to any script:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Validate Results

```python
# Check if metrics make sense
from experiments.run_analysis import validate_results

validate_results('results/raw')
# Should print warnings for anomalies
```

---

## Next Steps

1. ✅ Implement all architectures
2. ✅ Create scenario data files
3. ✅ Run test experiment
4. ✅ Run full batch (60 experiments)
5. ✅ Generate figures
6. ✅ Verify results match predictions
7. ✅ Update paper with actual numbers
8. ✅ Submit to ICLR workshop

**You're ready to implement! Start with a test run, then scale up.** 🚀