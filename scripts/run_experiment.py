"""Orquestador CLI unificado para ejecutar experimentos individuales o en lote."""

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    DATASET_DEFAULTS,
    EXPERIMENTS_ROOT,
    SEEDS_FINAL,
    SEEDS_SEARCH,
    VALID_ARCHS,
    VALID_DATASETS,
    VALID_TASKS,
    ExperimentConfig,
)
from src.trainer import run_single_experiment


def parse_args():
    p = argparse.ArgumentParser(description="Infraestructura experimental unificada (Fase 5/6)")
    p.add_argument("--mode", choices=["single", "smoke", "lr_search", "final"], default="single")
    p.add_argument("--dataset", choices=VALID_DATASETS, default="goemotions")
    p.add_argument("--task", choices=VALID_TASKS, default="sentiments")
    p.add_argument("--arch", choices=VALID_ARCHS, default="bert")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--output-root", type=str, default=str(EXPERIMENTS_ROOT))
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--force", action="store_true", help="Permite sobrescribir ejecuciones previas")
    p.add_argument("--smoke-test", action="store_true", help="Ejecución controlada reducida")
    p.add_argument("--smoke-samples", type=int, default=64)
    return p.parse_args()


def main():
    args = parse_args()

    if args.mode == "single":
        cfg = ExperimentConfig(
            dataset=args.dataset,
            task=args.task,
            arch=args.arch,
            learning_rate=args.lr,
            seed=args.seed,
            epochs=1 if args.smoke_test else args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            max_length=args.max_length,
            save_model=args.save_model,
            force_rerun=args.force,
            smoke_test=args.smoke_test,
            smoke_samples=args.smoke_samples,
            output_root=Path(args.output_root),
        )
        res = run_single_experiment(cfg)
        print("RESULT:", res)

    elif args.mode == "smoke":
        # Prueba controlada: 3 arquitecturas × 3 tareas (alternando ambos datasets para cubrir las 6 fuentes)
        smoke_matrix = [
            ("goemotions", "sentiments", "bert"),
            ("goemotions", "positive_emotions", "roberta"),
            ("goemotions", "negative_emotions", "deberta"),
            ("unified_emotions", "sentiments", "deberta"),
            ("unified_emotions", "positive_emotions", "bert"),
            ("unified_emotions", "negative_emotions", "roberta"),
        ]
        results = []
        for ds, task, arch in smoke_matrix:
            cfg = ExperimentConfig(
                dataset=ds,
                task=task,
                arch=arch,
                learning_rate=2e-5,
                seed=42,
                epochs=1,
                batch_size=16,
                max_length=args.max_length,
                force_rerun=args.force,
                smoke_test=True,
                smoke_samples=args.smoke_samples,
                output_root=Path(args.output_root),
            )
            res = run_single_experiment(cfg)
            results.append(res)
            print(f"[SMOKE OK] {res['run_id']} -> {res.get('metrics')}")
        print(f"\nSmoke suite completada: {len(results)}/{len(smoke_matrix)} ejecuciones exitosas.")

    elif args.mode == "lr_search":
        lrs = DATASET_DEFAULTS[args.dataset]["lr_grid"]
        for lr in lrs:
            for seed in SEEDS_SEARCH:
                cfg = ExperimentConfig(
                    dataset=args.dataset,
                    task=args.task,
                    arch=args.arch,
                    learning_rate=lr,
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    max_length=args.max_length,
                    force_rerun=args.force,
                    output_root=Path(args.output_root),
                )
                run_single_experiment(cfg)

    elif args.mode == "final":
        for seed in SEEDS_FINAL:
            cfg = ExperimentConfig(
                dataset=args.dataset,
                task=args.task,
                arch=args.arch,
                learning_rate=args.lr,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                max_length=args.max_length,
                save_model=args.save_model and (seed == SEEDS_FINAL[0]),
                force_rerun=args.force,
                output_root=Path(args.output_root),
            )
            run_single_experiment(cfg)


if __name__ == "__main__":
    main()
