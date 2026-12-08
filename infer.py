from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from model import MultimodalRecommender
from train import apply_mode_to_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user-id", type=int, required=True)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    return parser.parse_args()


def load_artifacts(artifacts_dir: str) -> tuple[dict, np.ndarray, np.ndarray, pd.DataFrame]:
    config_path = os.path.join(artifacts_dir, "config.json")
    text_path = os.path.join(artifacts_dir, "item_text_features.npy")
    image_path = os.path.join(artifacts_dir, "item_image_features.npy")
    train_path = os.path.join(artifacts_dir, "train_interactions.csv")

    if not os.path.exists(config_path):
        raise FileNotFoundError(
            "config.json not found. Please run train.py first."
        )

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    item_text_features = np.load(text_path)
    item_image_features = np.load(image_path)
    train_df = pd.read_csv(train_path)
    return config, item_text_features, item_image_features, train_df


def build_model(config: dict, device: torch.device) -> MultimodalRecommender:
    model = MultimodalRecommender(
        num_users=config["num_users"],
        num_items=config["num_items"],
        text_dim=config["text_dim"],
        image_dim=config["image_dim"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
    ).to(device)

    model_path = os.path.join(config["artifacts_dir"], "model.pt")
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def recommend(
    model: MultimodalRecommender,
    user_id: int,
    topk: int,
    mode: str,
    item_text_features: np.ndarray,
    item_image_features: np.ndarray,
    train_df: pd.DataFrame,
    device: torch.device,
) -> list[tuple[int, float]]:
    num_items = item_text_features.shape[0]

    seen_items = set(
        train_df.loc[train_df["user_id"] == user_id, "item_id"].astype(int).tolist()
    )
    candidate_items = np.array(
        [item_id for item_id in range(num_items) if item_id not in seen_items],
        dtype=np.int64,
    )
    if candidate_items.shape[0] == 0:
        return []

    user_ids = torch.full((len(candidate_items),), user_id, dtype=torch.long, device=device)
    item_ids = torch.tensor(candidate_items, dtype=torch.long, device=device)
    text_vecs = torch.tensor(item_text_features[candidate_items], dtype=torch.float32, device=device)
    image_vecs = torch.tensor(item_image_features[candidate_items], dtype=torch.float32, device=device)
    text_vecs, image_vecs = apply_mode_to_inputs(text_vecs, image_vecs, mode)

    scores = torch.sigmoid(model(user_ids, item_ids, text_vecs, image_vecs)).cpu().numpy()
    ranking_idx = np.argsort(-scores)[:topk]

    return [(int(candidate_items[i]), float(scores[i])) for i in ranking_idx]


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config, item_text_features, item_image_features, train_df = load_artifacts(args.artifacts_dir)

    if args.user_id < 0 or args.user_id >= int(config["num_users"]):
        raise ValueError(f"user-id must be between 0 and {int(config['num_users']) - 1}")

    model = build_model(config, device)
    top_items = recommend(
        model=model,
        user_id=args.user_id,
        topk=args.topk,
        mode=config.get("mode", "multimodal"),
        item_text_features=item_text_features,
        item_image_features=item_image_features,
        train_df=train_df,
        device=device,
    )

    print(f"[Info] Device: {device}")
    print(f"[Info] User: {args.user_id}")
    print(f"[Info] Top-{args.topk} recommendations (item_id, score):")
    for item_id, score in top_items:
        print(f"  - {item_id}, {score:.4f}")


if __name__ == "__main__":
    main()
