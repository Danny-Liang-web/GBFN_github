"""Evaluate a trained GBFN checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

from src.gbfn.data import PairDataset, collate_pairs, create_split_indices, load_gbfn_data, load_split_indices
from src.gbfn.model import GBFN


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
def predict(model: GBFN, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []
    for batch in loader:
        drug = batch["drug"].to(device)
        cell = batch["cell"].to(device)
        preds.append(model(drug, cell).cpu().numpy())
        trues.append(batch["target"].numpy())
    return np.concatenate(trues), np.concatenate(preds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/gbfn_full.yaml")
    parser.add_argument("--checkpoint", default="/outputs/gbfn/gbfn_best.pt")
    parser.add_argument("--split-dir", default="splits")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    data = load_gbfn_data(
        cfg["paths"]["drug_embeddings"],
        cfg["paths"]["cell_embeddings"],
        cfg["paths"]["ic50_matrix"],
    )

    split_dir = Path(args.split_dir)
    if (split_dir / "test_indices.csv").exists():
        _, _, test_idx = load_split_indices(split_dir)
    else:
        _, _, test_idx = create_split_indices(len(data.records), cfg["training"]["seed"])

    test_records = [data.records[i] for i in test_idx]
    test_loader = DataLoader(
        PairDataset(test_records, data.drug_map, data.cell_map),
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True,
        collate_fn=collate_pairs,
    )

    model = GBFN(
        drug_dim=data.drug_dim,
        cell_dim=data.cell_dim,
        drug_units=cfg["model"]["drug_units"],
        cell_units=cfg["model"]["cell_units"],
        head_units=cfg["model"]["head_units"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    y_true, y_pred = predict(model, test_loader, device)
    metrics = {"test_size": int(len(y_true)), **compute_metrics(y_true, y_pred)}
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
