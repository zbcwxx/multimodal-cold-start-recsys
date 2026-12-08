from __future__ import annotations

import numpy as np
import pandas as pd


def recall_at_k(ranked_item_ids: list[int], positive_items: set[int], k: int) -> float:
    if not positive_items:
        return 0.0
    top_k = ranked_item_ids[:k]
    hit = sum(1 for item in top_k if item in positive_items)
    return hit / float(len(positive_items))


def ndcg_at_k(ranked_item_ids: list[int], positive_items: set[int], k: int) -> float:
    top_k = ranked_item_ids[:k]
    dcg = 0.0
    for i, item_id in enumerate(top_k):
        if item_id in positive_items:
            dcg += 1.0 / np.log2(i + 2.0)

    ideal_hits = min(k, len(positive_items))
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(i + 2.0) for i in range(ideal_hits))
    return dcg / idcg


def build_user_positive_map(df: pd.DataFrame) -> dict[int, set[int]]:
    positive_df = df[df["label"] > 0]
    mapping: dict[int, set[int]] = {}
    for user_id, group in positive_df.groupby("user_id"):
        mapping[int(user_id)] = set(group["item_id"].astype(int).tolist())
    return mapping
