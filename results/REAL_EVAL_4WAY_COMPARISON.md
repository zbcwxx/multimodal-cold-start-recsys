## 4-Way Comparison (Multimodal, NDCG@10)

Runs:
- Old TF-IDF: `artifacts/real_eval_submission_final_tfidf`
- Old SBERT: `artifacts/real_eval_submission_final_sbert`
- Improved TF-IDF: `artifacts/real_eval_submission_improved_tfidf`
- Improved SBERT: `artifacts/real_eval_submission_improved_sbert`

| split | old_tfidf | old_sbert | improved_tfidf | improved_sbert |
|---|---:|---:|---:|---:|
| warm | 0.0100 | 0.0090 | 0.0354 | 0.0462 |
| user_cold | 0.0286 | 0.0355 | 0.1236 | 0.1921 |
| item_cold | 0.0079 | 0.0074 | 0.0040 | 0.0254 |

### Key Takeaways
- The improved pipeline significantly lifts `warm` and `user_cold`.
- `improved_sbert` is best on all three splits among the four settings.
- `improved_tfidf` regresses on `item_cold`, while `improved_sbert` strongly improves it.

### Acceptance Snapshot
- `improved_tfidf`: all splits `accepted=False`.
- `improved_sbert`: `item_cold` is `accepted=True`; `warm` and `user_cold` remain `False`.
