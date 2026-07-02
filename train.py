"""Train GBFN."""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.gbfn.data import PairDataset, collate_pairs, create_split_indices, load_gbfn_data, save_split_indices
from src.gbfn.model import GBFN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_warmup_lambda(total_steps: int, warmup_steps: int):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    return fn


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mse": mse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
        "pcc": float(pearsonr(y_true, y_pred)[0]),
    }


@torch.no_grad()
def predict(model: GBFN, loader: DataLoader, device: torch.device):
    model.eval()
    preds, trues, drug_ids, cell_ids = [], [], [], []
    for batch in loader:
        drug = batch["drug"].to(device)
        cell = batch["cell"].to(device)
        pred = model(drug, cell)
        preds.append(pred.cpu().numpy())
        trues.append(batch["target"].numpy())
        drug_ids.extend(batch["drug_id"])
        cell_ids.extend(batch["cell_id"])
    return np.concatenate(trues), np.concatenate(preds), drug_ids, cell_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gbfn_full.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["training"]["seed"])
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_gbfn_data(
        cfg["paths"]["drug_embeddings"],
        cfg["paths"]["cell_embeddings"],
        cfg["paths"]["ic50_matrix"],
    )
    train_idx, val_idx, test_idx = create_split_indices(len(data.records), cfg["training"]["seed"])
    save_split_indices(output_dir / "splits", train_idx, val_idx, test_idx)

    def make_loader(indices: np.ndarray, shuffle: bool) -> DataLoader:
        subset = [data.records[i] for i in indices]
        return DataLoader(
            PairDataset(subset, data.drug_map, data.cell_map),
            batch_size=cfg["training"]["batch_size"],
            shuffle=shuffle,
            num_workers=cfg["training"]["num_workers"],
            pin_memory=True,
            collate_fn=collate_pairs,
        )

    train_loader = make_loader(train_idx, True)
    val_loader = make_loader(val_idx, False)
    test_loader = make_loader(test_idx, False)

    model = GBFN(
        drug_dim=data.drug_dim,
        cell_dim=data.cell_dim,
        drug_units=cfg["model"]["drug_units"],
        cell_units=cfg["model"]["cell_units"],
        head_units=cfg["model"]["head_units"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    optimizer = Adam(model.parameters(), lr=cfg["training"]["learning_rate"], weight_decay=cfg["training"]["weight_decay"])
    total_steps = max(1, len(train_loader) * cfg["training"]["max_epochs"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        cosine_warmup_lambda(total_steps, cfg["training"]["warmup_steps"]),
    )
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    patience_count = 0
    start = time.time()
    for epoch in range(1, cfg["training"]["max_epochs"] + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            drug = batch["drug"].to(device)
            cell = batch["cell"].to(device)
            target = batch["target"].to(device)
            loss = criterion(model(drug, cell), target)
            loss.backward()
            optimizer.step()
            scheduler.step()

        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for batch in val_loader:
                drug = batch["drug"].to(device)
                cell = batch["cell"].to(device)
                target = batch["target"].to(device)
                val_sum += criterion(model(drug, cell), target).item() * len(target)
        val_loss = val_sum / len(val_loader.dataset)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= cfg["training"]["patience"]:
                break

    checkpoint = output_dir / "gbfn_best.pt"
    model.load_state_dict(best_state)
    torch.save(best_state, checkpoint)

    y_true, y_pred, drug_ids, cell_ids = predict(model, test_loader, device)
    metrics = compute_metrics(y_true, y_pred)
    elapsed = time.time() - start

    pred_csv = output_dir / "test_predictions.csv"
    with open(pred_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["drug_id", "cell_id", "observed_ic50", "predicted_ic50", "abs_error"])
        for drug_id, cell_id, obs, pred in zip(drug_ids, cell_ids, y_true, y_pred):
            writer.writerow([drug_id, cell_id, float(obs), float(pred), abs(float(obs) - float(pred))])

    summary = {
        "model": "GBFN-full",
        "test_size": int(len(y_true)),
        "elapsed_s": elapsed,
        "checkpoint": str(checkpoint),
        "prediction_csv": str(pred_csv),
        **metrics,
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
