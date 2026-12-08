# Experiment Summary

This report compares four model settings on the same synthetic dataset:
- multimodal
- text_only
- image_only
- id_only

Evaluation metrics: Recall@10, NDCG@10.

## Results

| mode | Recall@K(mean±std) | NDCG@K(mean±std) | latency(ms) | params(M) |
|---|---:|---:|---:|---:|
| multimodal | 0.1076±0.0167 | 0.0643±0.0110 | 0.384 | 0.149 |
| text_only | 0.1040±0.0006 | 0.0632±0.0033 | 0.393 | 0.149 |
| image_only | 0.1020±0.0094 | 0.0607±0.0052 | 0.400 | 0.149 |
| id_only | 0.0944±0.0010 | 0.0561±0.0024 | 0.386 | 0.149 |

## Key Observation

The best configuration in this run is `multimodal` with Recall@10=0.1076 and NDCG@10=0.0643.

## Figures

- `metrics_comparison.png`
- `training_loss_curves.png`