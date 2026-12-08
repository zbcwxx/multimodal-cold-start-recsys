from __future__ import annotations

import numpy as np
import pandas as pd


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_data(
    num_users: int = 300,
    num_items: int = 1000,
    interactions_per_user: int = 25,
    text_dim: int = 64,
    image_dim: int = 64,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Create a synthetic implicit-feedback dataset with multimodal item features.

    Returns:
        interactions_df: columns = [user_id, item_id, label]
        item_text_features: shape [num_items, text_dim]
        item_image_features: shape [num_items, image_dim]
    """
    rng = np.random.default_rng(seed)

    latent_dim = 16
    user_id_pref = rng.normal(0, 1, size=(num_users, latent_dim))
    user_text_pref = rng.normal(0, 1, size=(num_users, latent_dim))
    user_image_pref = rng.normal(0, 1, size=(num_users, latent_dim))

    item_id_latent = rng.normal(0, 1, size=(num_items, latent_dim))

    item_text_features = rng.normal(0, 1, size=(num_items, text_dim))
    item_image_features = rng.normal(0, 1, size=(num_items, image_dim))

    # Construct complementary modality-specific latent signals.
    text_proj = rng.normal(0, 0.35, size=(text_dim, latent_dim))
    image_proj = rng.normal(0, 0.35, size=(image_dim, latent_dim))
    item_text_latent = item_text_features @ text_proj
    item_image_latent = item_image_features @ image_proj

    rows = []
    for user_id in range(num_users):
        candidate_items = rng.choice(num_items, size=interactions_per_user * 3, replace=False)
        id_score = (
            item_id_latent[candidate_items] @ user_id_pref[user_id]
        ) / np.sqrt(latent_dim)
        text_score = (
            item_text_latent[candidate_items] @ user_text_pref[user_id]
        ) / np.sqrt(latent_dim)
        image_score = (
            item_image_latent[candidate_items] @ user_image_pref[user_id]
        ) / np.sqrt(latent_dim)
        logits = 0.35 * id_score + 0.35 * text_score + 0.30 * image_score
        probs = _sigmoid(logits)

        # Positive if probability is relatively high; creates implicit labels.
        labels = (probs > 0.55).astype(np.int64)
        # Ensure each user has at least one positive and one negative.
        if labels.sum() == 0:
            labels[rng.integers(0, labels.shape[0])] = 1
        if labels.sum() == labels.shape[0]:
            labels[rng.integers(0, labels.shape[0])] = 0

        # Keep a subset for balanced interactions.
        keep_idx = rng.choice(labels.shape[0], size=interactions_per_user, replace=False)
        for idx in keep_idx:
            rows.append(
                {
                    "user_id": int(user_id),
                    "item_id": int(candidate_items[idx]),
                    "label": int(labels[idx]),
                }
            )

    interactions_df = pd.DataFrame(rows)
    return interactions_df, item_text_features.astype(np.float32), item_image_features.astype(np.float32)


def train_val_test_split(
    interactions_df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    User-wise split for implicit recommendation training.
    """
    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []
    test_parts = []

    for _, group in interactions_df.groupby("user_id"):
        g = group.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
        n = len(g)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        n_test = max(1, n - n_train - n_val)

        train_parts.append(g.iloc[:n_train])
        val_parts.append(g.iloc[n_train : n_train + n_val])
        test_parts.append(g.iloc[n_train + n_val : n_train + n_val + n_test])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, val_df, test_df
