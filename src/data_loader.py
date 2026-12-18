"""Carga, validación, dataset PyTorch y cálculo de pesos de clase."""

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_task_data(dataset_dir: Path, smoke_test: bool = False, smoke_samples: int = 64) -> Tuple[dict, dict]:
    """Carga train/validation/test y metadata.json validando compatibilidad."""
    meta_path = dataset_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"No existe metadata.json en {dataset_dir}")

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    problem_type = meta.get("problem_type")
    if problem_type not in ("single_label_classification", "multi_label_classification"):
        raise ValueError(f"problem_type no soportado en metadata.json: {problem_type}")

    classes = meta.get("classes", [])
    n_labels = len(classes)
    if n_labels < 2:
        raise ValueError(f"Se requieren >= 2 clases, encontradas: {n_labels}")

    splits = {}
    for split_name in ("train", "validation", "test"):
        pq_path = dataset_dir / f"{split_name}.parquet"
        if not pq_path.is_file():
            raise FileNotFoundError(f"Falta {pq_path}")
        df = pd.read_parquet(pq_path)
        if "text" not in df.columns:
            raise ValueError(f"Falta columna 'text' en {pq_path}")
        if problem_type == "single_label_classification":
            if "label_id" not in df.columns:
                raise ValueError(f"Falta columna 'label_id' en {pq_path}")
            vals = df["label_id"].astype(int)
            if vals.min() < 0 or vals.max() >= n_labels:
                raise ValueError(f"label_id fuera de rango [0, {n_labels - 1}] en {pq_path}")
        else:
            if "labels" not in df.columns:
                raise ValueError(f"Falta columna 'labels' en {pq_path}")
            all_ids = [int(v) for row in df["labels"] for v in row]
            if not all_ids or min(all_ids) < 0 or max(all_ids) >= n_labels:
                raise ValueError(f"labels fuera de rango [0, {n_labels - 1}] en {pq_path}")

        if smoke_test:
            # Muestreo estratificado simple / equilibrado para smoke test
            n = min(len(df), smoke_samples if split_name == "train" else max(16, smoke_samples // 2))
            df = df.iloc[:n].copy().reset_index(drop=True)
        splits[split_name] = df

    return splits, meta


class EmotionDataset(Dataset):
    """Dataset pre-tokenizado compatible con single-label y multi-label."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int, problem_type: str, n_labels: int):
        texts = [str(t) for t in df["text"].tolist()]
        enc = tokenizer(
            texts,
            add_special_tokens=True,
            max_length=max_length,
            truncation=True,
            padding=False,
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.problem_type = problem_type
        self.pct_at_max = 100.0 * float(np.mean([len(x) >= max_length for x in self.input_ids]))

        if problem_type == "single_label_classification":
            self.labels = np.asarray(df["label_id"].tolist(), dtype=np.int64)
        else:
            self.labels = np.zeros((len(texts), n_labels), dtype=np.float32)
            for i, row in enumerate(df["labels"].tolist()):
                for lbl in row:
                    self.labels[i, int(lbl)] = 1.0

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        lbl = (
            int(self.labels[idx])
            if self.problem_type == "single_label_classification"
            else torch.from_numpy(self.labels[idx])
        )
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": lbl,
        }


class PaddingCollator:
    """Padding dinámico por lote a múltiplo de 8."""

    def __init__(self, tokenizer, problem_type: str, pad_to_multiple_of: int = 8):
        self.tokenizer = tokenizer
        self.problem_type = problem_type
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        batch = self.tokenizer.pad(
            [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features],
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        if self.problem_type == "single_label_classification":
            batch["labels"] = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        else:
            batch["labels"] = torch.stack([f["labels"] for f in features])
        return batch


def compute_loss_weights(
    train_df: pd.DataFrame, problem_type: str, n_labels: int, pos_weight_cap: float = 50.0
) -> torch.Tensor | None:
    """Calcula pos_weight (multi-label) o pesos balanceados por clase (single-label desbalanceado)."""
    if problem_type == "multi_label_classification":
        counts_pos = torch.zeros(n_labels, dtype=torch.float32)
        for row in train_df["labels"].tolist():
            for lbl in row:
                counts_pos[int(lbl)] += 1.0
        counts_neg = len(train_df) - counts_pos
        return (counts_neg / counts_pos.clamp(min=1.0)).clamp(max=pos_weight_cap)

    # Single-label: solo aplicar pesos si hay desbalanceo apreciable (ratio > 1.25)
    counts = train_df["label_id"].value_counts().reindex(range(n_labels), fill_value=0).to_numpy(dtype=np.float64)
    if counts.min() == 0:
        return None
    ratio = counts.max() / counts.min()
    if ratio <= 1.25:
        return None
    weights = len(train_df) / (n_labels * counts)
    return torch.tensor(weights, dtype=torch.float32)
