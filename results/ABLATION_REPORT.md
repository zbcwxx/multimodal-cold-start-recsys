# Ablation Report

Ablation path:
base -> plus_user_features -> plus_gating -> plus_mixed_neg -> plus_sbert

| ablation_id | split | NDCG@K(mean) | delta_vs_base | delta_vs_prev | Recall@K(mean) | train_s | p95_ms |
|---|---|---:|---:|---:|---:|---:|---:|
| base | item_cold | 0.0000 | +0.0000 | +0.0000 | 0.0000 | 9.73 | 3.447 |
| plus_gating | item_cold | 0.0014 | +0.0014 | +0.0014 | 0.0014 | 37.22 | 16.808 |
| plus_mixed_neg | item_cold | 0.0036 | +0.0036 | +0.0021 | 0.0018 | 32.28 | 11.182 |
| plus_sbert | item_cold | 0.0254 | +0.0254 | +0.0218 | 0.0147 | 34.90 | 15.625 |
| plus_user_features | item_cold | 0.0000 | +0.0000 | +0.0000 | 0.0000 | 37.81 | 11.096 |
| user_requested_text_mode | item_cold | 0.0036 | +0.0036 | +0.0000 | 0.0018 | 12.92 | 3.035 |
| base | user_cold | 0.0962 | +0.0000 | +0.0000 | 0.0159 | 9.85 | 3.239 |
| plus_gating | user_cold | 0.0819 | -0.0143 | -0.0320 | 0.0150 | 39.48 | 17.699 |
| plus_mixed_neg | user_cold | 0.1314 | +0.0352 | +0.0495 | 0.0214 | 36.39 | 16.835 |
| plus_sbert | user_cold | 0.1921 | +0.0959 | +0.0607 | 0.0349 | 36.35 | 15.767 |
| plus_user_features | user_cold | 0.1139 | +0.0177 | +0.0177 | 0.0222 | 38.42 | 12.440 |
| user_requested_text_mode | user_cold | 0.1314 | +0.0352 | +0.0000 | 0.0214 | 27.98 | 13.408 |
| base | warm | 0.0468 | +0.0000 | +0.0000 | 0.0257 | 9.89 | 2.049 |
| plus_gating | warm | 0.0315 | -0.0153 | -0.0098 | 0.0103 | 40.34 | 13.561 |
| plus_mixed_neg | warm | 0.0346 | -0.0122 | +0.0031 | 0.0154 | 36.17 | 14.917 |
| plus_sbert | warm | 0.0462 | -0.0007 | +0.0115 | 0.0142 | 34.98 | 9.973 |
| plus_user_features | warm | 0.0413 | -0.0055 | -0.0055 | 0.0236 | 35.64 | 7.821 |
| user_requested_text_mode | warm | 0.0346 | -0.0122 | +0.0000 | 0.0154 | 36.01 | 13.558 |