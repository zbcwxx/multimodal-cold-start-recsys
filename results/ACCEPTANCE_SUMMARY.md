# Acceptance Summary

Dual threshold for acceptance (primary metric NDCG@10):
- Relative improvement > 5%
- Absolute improvement > 0.005
- Statistical significance p < 0.05

| split | n_pairs | test | p_value | rel_imp | abs_imp | accepted |
|---|---:|---|---:|---:|---:|---|
| item_cold | 5 | paired_t | 0.0329 | 7.5936 | 0.0224 | True |
| user_cold | 5 | paired_t | 0.0006 | -0.5203 | -0.2083 | False |
| warm | 5 | paired_t | 0.0000 | -0.6069 | -0.0713 | False |

## Claim Boundary
- Current paper claim focuses on evaluation protocol correction + text feature enhancement.
- Vision modality on MovieLens is treated as future exploratory extension.