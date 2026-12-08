from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import generate_synthetic_data, train_val_test_split
from dataset import InteractionDataset
from metrics import build_user_positive_map, ndcg_at_k, recall_at_k
from model import MultimodalRecommender


@dataclass
class TrainConfig:
    num_users: int = 300
    num_items: int = 1000
    interactions_per_user: int = 25
    text_dim: int = 64
    image_dim: int = 64
    embedding_dim: int = 64
    hidden_dim: int = 128
    dropout: float = 0.2
    batch_size: int = 256
    epochs: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-5
    k: int = 10
    candidate_size: int = 100
    seed: int = 42
    artifacts_dir: str = "artifacts"
    mode: str = "multimodal"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def apply_mode_to_inputs(
    text_vec: torch.Tensor,
    image_vec: torch.Tensor,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "multimodal":
        return text_vec, image_vec
    if mode == "text_only":
        return text_vec, torch.zeros_like(image_vec)
    if mode == "image_only":
        return torch.zeros_like(text_vec), image_vec
    if mode == "id_only":
        return torch.zeros_like(text_vec), torch.zeros_like(image_vec)
    raise ValueError(f"Unsupported mode: {mode}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    mode: str,
) -> float:
    model.train()
    losses = []

    for batch in loader:
        user_id = batch["user_id"].to(device)
        item_id = batch["item_id"].to(device)
        text_vec = batch["text_vec"].to(device)
        image_vec = batch["image_vec"].to(device)
        label = batch["label"].to(device)
        text_vec, image_vec = apply_mode_to_inputs(text_vec, image_vec, mode)

        logits = model(user_id, item_id, text_vec, image_vec)
        loss = criterion(logits, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses))


@torch.no_grad()
def evaluate_ranking(
    model: nn.Module,
    test_df,
    train_df,
    item_text_features: np.ndarray,
    item_image_features: np.ndarray,
    num_items: int,
    k: int,
    candidate_size: int,
    device: torch.device,
    seed: int,
    mode: str,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)

    train_user_pos = build_user_positive_map(train_df)
    test_user_pos = build_user_positive_map(test_df)

    recalls = []
    ndcgs = []

    users = sorted(test_user_pos.keys())
    for user_id in users:
        positives = test_user_pos.get(user_id, set())
        if not positives:
            continue

        history = train_user_pos.get(user_id, set())
        available = np.array([i for i in range(num_items) if i not in history], dtype=np.int64)
        if available.shape[0] == 0:
            continue

        if available.shape[0] > candidate_size:
            candidates = rng.choice(available, size=candidate_size, replace=False)
        else:
            candidates = available

        # Ensure test positives are included in candidate pool.
        candidate_set = set(candidates.tolist())
        candidate_set.update(list(positives))
        candidates = np.array(sorted(candidate_set), dtype=np.int64)

        user_ids = torch.full((len(candidates),), int(user_id), dtype=torch.long, device=device)
        item_ids = torch.tensor(candidates, dtype=torch.long, device=device)
        text_vecs = torch.tensor(item_text_features[candidates], dtype=torch.float32, device=device)
        image_vecs = torch.tensor(item_image_features[candidates], dtype=torch.float32, device=device)
        text_vecs, image_vecs = apply_mode_to_inputs(text_vecs, image_vecs, mode)

        scores = torch.sigmoid(model(user_ids, item_ids, text_vecs, image_vecs)).cpu().numpy()
        ranked_idx = np.argsort(-scores)
        ranked_items = candidates[ranked_idx].tolist()

        recalls.append(recall_at_k(ranked_items, positives, k))
        ndcgs.append(ndcg_at_k(ranked_items, positives, k))

    return {
        f"Recall@{k}": float(np.mean(recalls) if recalls else 0.0),
        f"NDCG@{k}": float(np.mean(ndcgs) if ndcgs else 0.0),
        "num_eval_users": float(len(recalls)),
    }


def save_artifacts(
    model: nn.Module,
    config: TrainConfig,
    item_text_features: np.ndarray,
    item_image_features: np.ndarray,
    metrics: dict[str, float],
    train_df: pd.DataFrame,
    train_losses: list[float],
) -> None:
    os.makedirs(config.artifacts_dir, exist_ok=True)

    model_path = os.path.join(config.artifacts_dir, "model.pt")
    torch.save(model.state_dict(), model_path)

    np.save(os.path.join(config.artifacts_dir, "item_text_features.npy"), item_text_features)
    np.save(os.path.join(config.artifacts_dir, "item_image_features.npy"), item_image_features)

    with open(os.path.join(config.artifacts_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)

    with open(os.path.join(config.artifacts_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(config.artifacts_dir, "train_losses.json"), "w", encoding="utf-8") as f:
        json.dump({"losses": train_losses}, f, indent=2)

    train_df.to_csv(
        os.path.join(config.artifacts_dir, "train_interactions.csv"),
        index=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--mode",
        type=str,
        default="multimodal",
        choices=["multimodal", "text_only", "image_only", "id_only"],
    )
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    return parser.parse_args()


def run_training(config: TrainConfig) -> dict[str, float]:
    set_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Info] Device: {device} | Mode: {config.mode}")

    interactions_df, item_text_features, item_image_features = generate_synthetic_data(
        num_users=config.num_users,
        num_items=config.num_items,
        interactions_per_user=config.interactions_per_user,
        text_dim=config.text_dim,
        image_dim=config.image_dim,
        seed=config.seed,
    )
    train_df, val_df, test_df = train_val_test_split(interactions_df, seed=config.seed)
    print(
        f"[Info] split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )

    train_ds = InteractionDataset(train_df, item_text_features, item_image_features)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)

    model = MultimodalRecommender(
        num_users=config.num_users,
        num_items=config.num_items,
        text_dim=config.text_dim,
        image_dim=config.image_dim,
        embedding_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    train_losses: list[float] = []
    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            mode=config.mode,
        )
        train_losses.append(train_loss)
        print(f"[Train] epoch={epoch:02d} loss={train_loss:.4f}")

    metrics = evaluate_ranking(
        model=model,
        test_df=test_df,
        train_df=train_df,
        item_text_features=item_text_features,
        item_image_features=item_image_features,
        num_items=config.num_items,
        k=config.k,
        candidate_size=config.candidate_size,
        device=device,
        seed=config.seed,
        mode=config.mode,
    )
    print(f"[Eval] {metrics}")

    save_artifacts(
        model=model,
        config=config,
        item_text_features=item_text_features,
        item_image_features=item_image_features,
        metrics=metrics,
        train_df=train_df,
        train_losses=train_losses,
    )
    print(f"[Done] artifacts saved to: {config.artifacts_dir}")
    return metrics


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        k=args.k,
        mode=args.mode,
        artifacts_dir=args.artifacts_dir,
    )
    run_training(config)


if __name__ == "__main__":
    main()
