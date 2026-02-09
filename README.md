# multi-agent memory interference project

research implementation for iclr 2026 memagents workshop paper:
**"retrieval scoping in multi-agent memory: evidence for dynamic isolation mechanisms"**

## repository structure

```
multiagent-memory-project/
├── readme.md                          # this file
├── requirements.txt                   # python dependencies
├── setup.py                          # package setup
│
├── src/                              # source code
│   ├── __init__.py
│   ├── architectures/                # memory architecture implementations
│   │   ├── __init__.py
│   │   ├── base.py                   # base memory architecture
│   │   ├── shared_rag.py            # shared rag implementation
│   │   ├── filtered_shared_rag.py   # filtered shared rag implementation (new)
│   │   ├── namespaced_rag.py        # namespaced rag implementation
│   │   ├── unified_compression.py   # unified compression implementation
│   │   └── federated_compression.py # federated compression implementation
│   │
│   ├── agents/                       # agent implementations
│   │   ├── __init__.py
│   │   ├── base_agent.py            # base agent class
│   │   ├── debugging_agent.py       # debugging specialist agents
│   │   ├── support_agent.py         # customer support agents
│   │   └── research_agent.py        # research agents
│   │
│   ├── scenarios/                    # scenario implementations
│   │   ├── __init__.py
│   │   ├── base_scenario.py         # base scenario class
│   │   ├── debugging.py             # debugging scenario
│   │   ├── customer_support.py      # customer support scenario
│   │   └── research.py              # research scenario
│   │
│   ├── metrics/                      # evaluation metrics
│   │   ├── __init__.py
│   │   ├── individual.py            # individual performance metrics
│   │   ├── interference.py          # interference metrics
│   │   ├── collective.py            # collective performance metrics
│   │   └── specialization.py        # specialization metrics
│   │
│   └── utils/                        # utilities
│       ├── __init__.py
│       ├── embeddings.py            # embedding utilities
│       ├── llm_client.py            # llm api client (gemini)
│       └── data_loader.py           # data loading utilities
│
├── configs/                          # configuration files
│   ├── architectures/               # architecture configs
│   │   ├── shared_rag.yaml
│   │   ├── filtered_shared_rag.yaml
│   │   ├── namespaced_rag.yaml
│   │   ├── unified_compression.yaml
│   │   └── federated_compression.yaml
│   │
│   ├── scenarios/                   # scenario configs
│   │   ├── debugging.yaml
│   │   ├── customer_support.yaml
│   │   └── research.yaml
│   │
│   └── experiments/                 # experiment configs
│       └── full_run.yaml
│
├── data/                            # input data
│   ├── debugging/
│   ├── customer_support/
│   └── research/
│
├── experiments/                     # experiment scripts
│   ├── run_single.py               # run single experiment
│   ├── run_batch.py                # run batch experiments
│   └── run_analysis.py             # analyze results
│
├── scripts/                         # utility scripts
│   ├── setup_data.py               # setup/generate data
│   ├── verify_setup.py             # verify installation
│   └── generate_figures.py         # generate paper figures
│
├── results/                         # experimental results (gitignored)
│   ├── raw/                        # raw results json files
│   ├── processed/                  # processed metrics
│   └── summary/                    # summary statistics
│
└── examples/                        # example scripts
```

## quick start

```bash
# 1. clone repository
git clone <your-repo>
cd multiagent-memory-project

# 2. install dependencies
pip install -r requirements.txt
pip install -e .

# 3. set up environment variables
# add your keys to .env file
# google_api_key="your-gemini-api-key"
# groq_api_key="your-groq-api-key"

# 4. verify setup
python scripts/verify_setup.py

# 5. generate sample data (if needed)
python scripts/setup_data.py

# 6. run single experiment (test)
python experiments/run_single.py \
  --scenario debugging \
  --architecture filtered_shared_rag \
  --output results/test_run.json

# 7. run full batch of experiments
python experiments/run_batch.py \
  --config configs/experiments/full_run.yaml
```

## architecture implementation

each memory architecture is implemented as a python class inheriting from `basememory`:

- **shared rag**: single vector database, all agents share (naive baseline)
- **filtered shared rag**: single vector database with agent-id metadata filtering (recommended, 0% contamination)
- **namespaced rag**: per-agent vector databases with cross-access
- **unified compression**: single json schema, last-write-wins
- **federated compression**: per-agent schemas with reconciliation

see `src/architectures/` for implementations.

## running experiments

### single experiment
```python
from src.scenarios import debuggingscenario
from src.architectures import filteredsharedrag
from src.metrics import calculate_all_metrics

# setup
scenario = debuggingscenario()
architecture = filteredsharedrag()

# run
result = scenario.run(architecture, num_turns=50)

# evaluate
metrics = calculate_all_metrics(result)
print(f"task completion: {metrics['task_completion']:.2%}")
```

### batch experiments
the `run_batch.py` script runs all experiments across scenarios and architectures.

## citation

if you use this code, please cite:

```bibtex
@inproceedings{singh2026retrieval,
  title={retrieval scoping in multi-agent memory: evidence for dynamic isolation mechanisms},
  author={singh, aarushi},
  booktitle={iclr 2026 workshop on memory for llm-based agentic systems},
  year={2026}
}
```

## license

mit license