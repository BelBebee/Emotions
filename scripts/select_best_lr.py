"""Selecciona el mejor learning rate por (dataset, task, arch) usando val_macro_f1 en semillas de búsqueda."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    DATASET_DEFAULTS,
    EXPERIMENTS_ROOT,
    SEEDS_SEARCH,
    VALID_ARCHS,
    VALID_DATASETS,
    VALID_TASKS,
    lr_tag,
)


def main():
    p = argparse.ArgumentParser(description="Selección de mejor LR en validación (Fase 6)")
    p.add_argument("--experiments-root", type=str, default=str(EXPERIMENTS_ROOT))
    p.add_argument("--equiv-tol", type=float, default=0.001, help="Tolerancia de equivalencia para priorizar LR más bajo")
    p.add_argument("--out-json", type=str, default=str(EXPERIMENTS_ROOT / "selected_lrs.json"))
    args = p.parse_args()

    exp_root = Path(args.experiments_root)
    rows = []
    selected = {}

    for ds in VALID_DATASETS:
        lrs = DATASET_DEFAULTS[ds]["lr_grid"]
        for task in VALID_TASKS:
            for arch in VALID_ARCHS:
                out_dir = exp_root / ds / task / "outputs"
                lr_scores = []
                for lr in lrs:
                    vals = []
                    for seed in SEEDS_SEARCH:
                        run_id = f"{ds}_{task}_{arch}_lr{lr_tag(lr)}_s{seed}"
                        summary_path = out_dir / f"{run_id}_summary.json"
                        if summary_path.is_file():
                            with open(summary_path, encoding="utf-8") as f:
                                data = json.load(f)
                            val_f1 = data.get("metrics", {}).get("val_macro_f1")
                            if val_f1 is not None:
                                vals.append(float(val_f1))
                    mean_f1 = float(np.mean(vals)) if vals else np.nan
                    std_f1 = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    lr_scores.append((lr, mean_f1, std_f1, len(vals)))
                    rows.append({
                        "dataset": ds,
                        "task": task,
                        "arch": arch,
                        "lr": lr,
                        "n_seeds": len(vals),
                        "val_macro_f1_mean": round(mean_f1, 4) if np.isfinite(mean_f1) else None,
                        "val_macro_f1_std": round(std_f1, 4) if np.isfinite(mean_f1) else None,
                    })

                valid_scores = [x for x in lr_scores if np.isfinite(x[1])]
                if valid_scores:
                    best_mean = max(x[1] for x in valid_scores)
                    # Regla aprobada: si varios valores son prácticamente equivalentes, priorizar el LR más bajo
                    candidates = sorted([x for x in valid_scores if (best_mean - x[1]) <= args.equiv_tol], key=lambda x: x[0])
                    chosen_lr, chosen_mean, chosen_std, n_s = candidates[0]
                    selected[f"{ds}__{task}__{arch}"] = {
                        "dataset": ds,
                        "task": task,
                        "arch": arch,
                        "selected_lr": chosen_lr,
                        "val_macro_f1_mean": round(chosen_mean, 4),
                        "val_macro_f1_std": round(chosen_std, 4),
                        "n_seeds": n_s,
                    }

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2, ensure_ascii=False)
    print(f"\nSelección guardada en: {out_path} ({len(selected)}/18 combinaciones)")


if __name__ == "__main__":
    main()
