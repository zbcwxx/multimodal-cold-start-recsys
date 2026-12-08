from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class InteractionDataset(Dataset):
    def __init__(
        self,
        interactions_df: pd.DataFrame,
        item_text_features: np.ndarray,
        item_image_features: np.ndarray,
    ) -> None:
        self.user_ids = interactions_df["user_id"].to_numpy(dtype=np.int64)
        self.item_ids = interactions_df["item_id"].to_numpy(dtype=np.int64)
        self.labels = interactions_df["label"].to_numpy(dtype=np.float32)
        self.text_features = item_text_features
        self.image_features = item_image_features

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item_id = self.item_ids[idx]
        return {
            "user_id": torch.tensor(self.user_ids[idx], dtype=torch.long),
            "item_id": torch.tensor(item_id, dtype=torch.long),
            "text_vec": torch.tensor(self.text_features[item_id], dtype=torch.float32),
            "image_vec": torch.tensor(self.image_features[item_id], dtype=torch.float32),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
        }
