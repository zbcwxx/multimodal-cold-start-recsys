from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from train import TrainConfig, run_training
from model import MultimodalRecommender


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--latency-batch-size", type=int, default=100)
    parser.add_argument("--latency-runs", type=int, default=80)
    parser.add_argument("--out-dir", type=str, default="artifacts/experiments")
    return parser.parse_args()


def load_losses(path: str) -> list[float]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj["losses"]


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_from_run(run_dir: str) -> tuple[MultimodalRecommender, dict]:
    config = load_config(os.path.join(run_dir, "config.json"))
    model = MultimodalRecommender(
        num_users=config["num_users"],
        num_items=config["num_items"],
        text_dim=config["text_dim"],
        image_dim=config["image_dim"],
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
    )
    state_dict = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model, config


@torch.no_grad()
def benchmark_latency_ms(
    model: MultimodalRecommender,
    config: dict,
    batch_size: int,
    runs: int,
) -> float:
    user_ids = torch.randint(0, config["num_users"], (batch_size,), dtype=torch.long)
    item_ids = torch.randint(0, config["num_items"], (batch_size,), dtype=torch.long)
    text_vecs = torch.randn(batch_size, config["text_dim"], dtype=torch.float32)
    image_vecs = torch.randn(batch_size, config["image_dim"], dtype=torch.float32)

    for _ in range(10):
        _ = model(user_ids, item_ids, text_vecs, image_vecs)

    start = time.perf_counter()
    for _ in range(runs):
        _ = model(user_ids, item_ids, text_vecs, image_vecs)
    elapsed = time.perf_counter() - start
    return (elapsed / runs) * 1000.0


def count_parameters(model: MultimodalRecommender) -> int:
    return sum(p.numel() for p in model.parameters())


def plot_metrics(summary_df: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].bar(summary_df["mode"], summary_df["Recall@K_mean"], color="#3b82f6")
    axes[0].set_title("Recall@K by Mode")
    axes[0].set_ylabel("Recall")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(summary_df["mode"], summary_df["NDCG@K_mean"], color="#10b981")
    axes[1].set_title("NDCG@K by Mode")
    axes[1].set_ylabel("NDCG")
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "metrics_comparison.png"), dpi=180)
    plt.close(fig)


def plot_training_losses(loss_curves: dict[str, list[float]], out_dir: str) -> None:
    plt.figure(figsize=(8, 4))
    for mode, losses in loss_curves.items():
        plt.plot(range(1, len(losses) + 1), losses, marker="o", label=mode)
    plt.xlabel("Epoch")
    plt.ylabel("Train Loss")
    plt.title("Training Loss Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_loss_curves.png"), dpi=180)
    plt.close()


def save_markdown_report(summary_df: pd.DataFrame, out_dir: str, k: int) -> None:
    best_row = summary_df.sort_values(
        by=["NDCG@K_mean", "Recall@K_mean"], ascending=False
    ).iloc[0]
    table_lines = [
        "| mode | Recall@K(mean±std) | NDCG@K(mean±std) | latency(ms) | params(M) |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in summary_df.iterrows():
        table_lines.append(
            f"| {row['mode']} | {row['Recall@K_mean']:.4f}±{row['Recall@K_std']:.4f} | "
            f"{row['NDCG@K_mean']:.4f}±{row['NDCG@K_std']:.4f} | "
            f"{row['latency_ms_mean']:.3f} | {row['params_million_mean']:.3f} |"
        )

    lines = [
        "# Experiment Summary",
        "",
        "This report compares four model settings on the same synthetic dataset:",
        "- multimodal",
        "- text_only",
        "- image_only",
        "- id_only",
        "",
        f"Evaluation metrics: Recall@{k}, NDCG@{k}.",
        "",
        "## Results",
        "",
        *table_lines,
        "",
        "## Key Observation",
        "",
        (
            f"The best configuration in this run is `{best_row['mode']}` "
            f"with Recall@{k}={best_row['Recall@K_mean']:.4f} and NDCG@{k}={best_row['NDCG@K_mean']:.4f}."
        ),
        "",
        "## Figures",
        "",
        "- `metrics_comparison.png`",
        "- `training_loss_curves.png`",
    ]
    with open(os.path.join(out_dir, "EXPERIMENT_SUMMARY.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    modes = ["multimodal", "text_only", "image_only", "id_only"]
    base = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, k=args.k)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    rows: list[dict[str, float | str | int]] = []
    loss_curves: dict[str, list[float]] = {}

    for mode in modes:
        seed_losses = []
        for seed in seeds:
            run_dir = os.path.join(args.out_dir, mode, f"seed_{seed}")
            cfg = replace(base, mode=mode, artifacts_dir=run_dir, seed=seed)
            metrics = run_training(cfg)

            model, cfg_json = load_model_from_run(run_dir)
            latency_ms = benchmark_latency_ms(
                model=model,
                config=cfg_json,
                batch_size=args.latency_batch_size,
                runs=args.latency_runs,
            )
            params_million = count_parameters(model) / 1_000_000.0

            rows.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "Recall@K": metrics[f"Recall@{args.k}"],
                    "NDCG@K": metrics[f"NDCG@{args.k}"],
                    "num_eval_users": metrics["num_eval_users"],
                    "latency_ms": latency_ms,
                    "params_million": params_million,
                }
            )
            seed_losses.append(load_losses(os.path.join(run_dir, "train_losses.json")))

        loss_curves[mode] = np.mean(np.array(seed_losses), axis=0).tolist()

    raw_df = pd.DataFrame(rows)
    raw_df.to_csv(os.path.join(args.out_dir, "raw_runs.csv"), index=False)

    summary_df = (
        raw_df.groupby("mode", as_index=False)
        .agg(
            Recall_atK_mean=("Recall@K", "mean"),
            Recall_atK_std=("Recall@K", "std"),
            NDCG_atK_mean=("NDCG@K", "mean"),
            NDCG_atK_std=("NDCG@K", "std"),
            num_eval_users_mean=("num_eval_users", "mean"),
            latency_ms_mean=("latency_ms", "mean"),
            params_million_mean=("params_million", "mean"),
        )
        .rename(
            columns={
                "Recall_atK_mean": "Recall@K_mean",
                "Recall_atK_std": "Recall@K_std",
                "NDCG_atK_mean": "NDCG@K_mean",
                "NDCG_atK_std": "NDCG@K_std",
            }
        )
    )
    summary_df["Recall@K_std"] = summary_df["Recall@K_std"].fillna(0.0)
    summary_df["NDCG@K_std"] = summary_df["NDCG@K_std"].fillna(0.0)
    summary_df = summary_df.sort_values(by="NDCG@K_mean", ascending=False)

    summary_csv = os.path.join(args.out_dir, "summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    plot_metrics(summary_df, args.out_dir)
    plot_training_losses(loss_curves, args.out_dir)
    save_markdown_report(summary_df, args.out_dir, args.k)

    print(f"[Done] Experiment suite completed. Summary: {summary_csv}")


if __name__ == "__main__":
    main()
