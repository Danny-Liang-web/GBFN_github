"""Data loading and split utilities for GBFN."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


@dataclass(frozen=True)
class GBFNData:
    records: list[tuple[str, str, float]]
    drug_map: dict[str, np.ndarray]
    cell_map: dict[str, np.ndarray]
    drug_dim: int
    cell_dim: int


class PairDataset(Dataset):
    def __init__(
        self,
        records: Sequence[tuple[str, str, float]],
        drug_map: dict[str, np.ndarray],
        cell_map: dict[str, np.ndarray],
    ) -> None:
        self.records = list(records)
        self.drug_map = drug_map
        self.cell_map = cell_map

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        drug_id, cell_id, ic50 = self.records[idx]
        return {
            "drug_id": drug_id,
            "cell_id": cell_id,
            "drug": torch.tensor(self.drug_map[drug_id], dtype=torch.float32),
            "cell": torch.tensor(self.cell_map[cell_id], dtype=torch.float32),
            "target": torch.tensor(ic50, dtype=torch.float32),
        }


def collate_pairs(batch: Sequence[dict[str, torch.Tensor | str]]) -> dict[str, torch.Tensor | list[str]]:
    return {
        "drug_id": [str(item["drug_id"]) for item in batch],
        "cell_id": [str(item["cell_id"]) for item in batch],
        "drug": torch.stack([item["drug"] for item in batch if isinstance(item["drug"], torch.Tensor)]),
        "cell": torch.stack([item["cell"] for item in batch if isinstance(item["cell"], torch.Tensor)]),
        "target": torch.stack([item["target"] for item in batch if isinstance(item["target"], torch.Tensor)]),
    }


def load_gbfn_data(
    drug_embeddings_path: str | Path,
    cell_embeddings_path: str | Path,
    ic50_matrix_path: str | Path,
) -> GBFNData:
    drug_df = pd.read_pickle(drug_embeddings_path)
    drug_map = {
        row["drugs"]: np.asarray(row["embedding"], dtype=np.float32)
        for _, row in drug_df.iterrows()
    }

    cell_df = pd.read_pickle(cell_embeddings_path)
    cell_map = {
        str(cell_id): row.values.astype(np.float32)
        for cell_id, row in cell_df.iterrows()
    }

    ic50_df = pd.read_csv(ic50_matrix_path)
    if "Unnamed: 0" in ic50_df.columns:
        ic50_df = ic50_df.drop(columns=["Unnamed: 0"])
    if "X" in ic50_df.columns:
        ic50_df = ic50_df.rename(columns={"X": "Drug"})
    if "Drug" not in ic50_df.columns:
        ic50_df = ic50_df.rename(columns={ic50_df.columns[0]: "Drug"})

    melted = ic50_df.melt(id_vars="Drug", var_name="Cell", value_name="IC50").dropna(subset=["IC50"])
    common_drugs = set(drug_map) & set(melted["Drug"])
    common_cells = set(cell_map) & set(melted["Cell"])
    aligned = melted[
        melted["Drug"].isin(common_drugs) & melted["Cell"].isin(common_cells)
    ].reset_index(drop=True)

    records = list(zip(aligned["Drug"], aligned["Cell"], aligned["IC50"].astype(float)))
    return GBFNData(
        records=records,
        drug_map=drug_map,
        cell_map=cell_map,
        drug_dim=len(next(iter(drug_map.values()))),
        cell_dim=len(next(iter(cell_map.values()))),
    )


def create_split_indices(n_items: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(n_items)
    train_idx, tmp_idx = train_test_split(indices, test_size=0.2, random_state=seed)
    val_idx, test_idx = train_test_split(tmp_idx, test_size=0.5, random_state=seed)
    return train_idx, val_idx, test_idx


def save_split_indices(split_dir: str | Path, train_idx: np.ndarray, val_idx: np.ndarray, test_idx: np.ndarray) -> None:
    split_path = Path(split_dir)
    split_path.mkdir(parents=True, exist_ok=True)
    np.savetxt(split_path / "train_indices.csv", train_idx, fmt="%d", delimiter=",")
    np.savetxt(split_path / "val_indices.csv", val_idx, fmt="%d", delimiter=",")
    np.savetxt(split_path / "test_indices.csv", test_idx, fmt="%d", delimiter=",")


def load_split_indices(split_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_path = Path(split_dir)
    train_idx = np.loadtxt(split_path / "train_indices.csv", dtype=np.int64, delimiter=",")
    val_idx = np.loadtxt(split_path / "val_indices.csv", dtype=np.int64, delimiter=",")
    test_idx = np.loadtxt(split_path / "test_indices.csv", dtype=np.int64, delimiter=",")
    return train_idx, val_idx, test_idx
