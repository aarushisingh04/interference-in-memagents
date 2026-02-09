# Statistical Analysis Report

**Total Experiments:** 60

**Architectures:** federated_compression, namespaced_rag, shared_rag, unified_compression

**Scenarios:** customer_support, debugging, research


## Summary Statistics


### Task Completion

| Architecture | Mean | Std Dev | 95% CI | n |
|---|---|---|---|---|
| Federated Compression | 0.667 | 0.239 | ±0.125 | 15 |
| Namespaced Rag | 0.665 | 0.246 | ±0.129 | 15 |
| Shared Rag | 0.689 | 0.207 | ±0.109 | 15 |
| Unified Compression | 0.695 | 0.196 | ±0.103 | 15 |

### Cross-Contamination

| Architecture | Mean | Std Dev | 95% CI | n |
|---|---|---|---|---|
| Federated Compression | 0.780 | 0.184 | ±0.096 | 15 |
| Namespaced Rag | 0.094 | 0.003 | ±0.002 | 15 |
| Shared Rag | 0.630 | 0.351 | ±0.184 | 15 |
| Unified Compression | 0.699 | 0.425 | ±0.223 | 15 |

**Significant Differences (p < 0.05):**
- federated_compression vs namespaced_rag: p=0.0000, Cohen's d=5.10 (large)
- namespaced_rag vs shared_rag: p=0.0000, Cohen's d=-2.08 (large)
- namespaced_rag vs unified_compression: p=0.0000, Cohen's d=-1.94 (large)

### Complementarity

| Architecture | Mean | Std Dev | 95% CI | n |
|---|---|---|---|---|
| Federated Compression | 0.639 | 0.196 | ±0.103 | 15 |
| Namespaced Rag | 0.582 | 0.251 | ±0.132 | 15 |
| Shared Rag | 0.519 | 0.319 | ±0.167 | 15 |
| Unified Compression | 0.673 | 0.166 | ±0.087 | 15 |

### Domain Purity

| Architecture | Mean | Std Dev | 95% CI | n |
|---|---|---|---|---|
| Federated Compression | 1.000 | 0.000 | ±0.000 | 15 |
| Namespaced Rag | 1.000 | 0.000 | ±0.000 | 15 |
| Shared Rag | 1.000 | 0.000 | ±0.000 | 15 |
| Unified Compression | 1.000 | 0.000 | ±0.000 | 15 |

### Response Diversity

| Architecture | Mean | Std Dev | 95% CI | n |
|---|---|---|---|---|
| Federated Compression | 0.899 | 0.131 | ±0.069 | 15 |
| Namespaced Rag | 0.884 | 0.155 | ±0.081 | 15 |
| Shared Rag | 0.889 | 0.140 | ±0.073 | 15 |
| Unified Compression | 0.911 | 0.117 | ±0.061 | 15 |