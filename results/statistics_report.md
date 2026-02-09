# Statistical Analysis Report

## Federated vs Shared RAG (Complementarity)
- Federated mean: 0.639 ± 0.196
- Shared RAG mean: 0.519 ± 0.319
- t-statistic: 1.203
- p-value: 0.2390
- Significant at α=0.05: No

## Per-Architecture Summary

| Architecture | N | Complementarity | Contamination | Task Completion |
|---|---|---|---|---|
| Shared RAG | 15 | 0.519±0.319 | 0.630±0.351 | 68.9%±20.7% |
| Namespaced RAG | 15 | 0.582±0.251 | 0.094±0.003 | 66.5%±24.6% |
| Unified Compression | 15 | 0.673±0.166 | 0.699±0.425 | 69.5%±19.6% |
| Federated Compression | 15 | 0.639±0.196 | 0.780±0.184 | 66.7%±23.9% |