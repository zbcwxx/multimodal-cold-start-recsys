# Real Data Benchmark Report

Dataset: MovieLens-100K (real data)
Metrics: Recall@10, NDCG@10

## Summary Table

| split | model | dim | Recall(mean±ci95) | NDCG(mean±ci95) | train_s | p50_ms | p95_ms | params(M) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| item_cold | multimodal | 32 | 0.0147±0.0078 | 0.0254±0.0136 | 27.36 | 7.46 | 11.83 | 0.162 |
| item_cold | lightgcn | 32 | 0.0022±0.0007 | 0.0027±0.0008 | 34.64 | 0.27 | 0.43 | 0.084 |
| item_cold | bpr | 32 | 0.0011±0.0007 | 0.0016±0.0010 | 17.27 | 2.63 | 3.96 | 0.162 |
| item_cold | mf | 32 | 0.0010±0.0003 | 0.0014±0.0006 | 10.39 | 1.92 | 2.51 | 0.162 |
| item_cold | popularity | 32 | 0.0000±0.0000 | 0.0000±0.0000 | 0.00 | 0.00 | 0.01 | 0.000 |
| user_cold | popularity | 32 | 0.0838±0.0036 | 0.4004±0.0087 | 0.00 | 0.00 | 0.00 | 0.000 |
| user_cold | multimodal | 32 | 0.0349±0.0043 | 0.1921±0.0419 | 32.76 | 7.11 | 14.04 | 0.162 |
| user_cold | bpr | 32 | 0.0222±0.0048 | 0.1202±0.0126 | 18.09 | 3.00 | 4.07 | 0.162 |
| user_cold | mf | 32 | 0.0185±0.0036 | 0.1086±0.0186 | 12.46 | 2.52 | 3.16 | 0.162 |
| user_cold | lightgcn | 32 | 0.0093±0.0011 | 0.0503±0.0081 | 34.71 | 0.30 | 0.46 | 0.084 |
| warm | popularity | 32 | 0.0756±0.0000 | 0.1174±0.0000 | 0.00 | 0.00 | 0.00 | 0.000 |
| warm | multimodal | 32 | 0.0142±0.0005 | 0.0462±0.0044 | 11.95 | 2.71 | 3.21 | 0.162 |
| warm | mf | 32 | 0.0145±0.0027 | 0.0310±0.0036 | 16.72 | 2.94 | 3.72 | 0.162 |
| warm | bpr | 32 | 0.0123±0.0025 | 0.0288±0.0044 | 19.23 | 2.94 | 3.90 | 0.162 |
| warm | lightgcn | 32 | 0.0108±0.0028 | 0.0213±0.0039 | 26.36 | 0.21 | 0.31 | 0.084 |

## Notes

- `user_cold`: users not seen in training.
- `item_cold`: items not seen in training.
- Group analysis columns are in `summary_real.csv`.