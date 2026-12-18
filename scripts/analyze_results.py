"""Fase 7: Evaluación y análisis comparativo de las 18 combinaciones (90 ejecuciones finales).

Lee los artefactos en `experiments/` y genera tablas, gráficos, matrices de confusión
y análisis de errores bajo `analysis/`.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    EXPERIMENTS_ROOT,
    SEEDS_FINAL,
    VALID_ARCHS,
    VALID_DATASETS,
    VALID_TASKS,
    lr_tag,
)

ANALYSIS_DIR = ROOT_DIR / "results" / "analysis"
FIG_DIR = ANALYSIS_DIR / "figures"
TABLE_DIR = ANALYSIS_DIR / "tables"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

ARCH_LABELS = {"bert": "BERT", "roberta": "RoBERTa", "deberta": "DeBERTa v3"}
TASK_LABELS = {
    "sentiments": "Sentiments",
    "positive_emotions": "Positive Emotions",
    "negative_emotions": "Negative Emotions",
}
DS_LABELS = {"goemotions": "GoEmotions", "unified_emotions": "Unified Emotions"}


def load_selected_lrs() -> dict:
    with open(EXPERIMENTS_ROOT / "selected_lrs.json", encoding="utf-8") as f:
        return json.load(f)


def collect_per_run_metrics(selected: dict) -> pd.DataFrame:
    rows = []
    for ds in VALID_DATASETS:
        for task in VALID_TASKS:
            for arch in VALID_ARCHS:
                key = f"{ds}__{task}__{arch}"
                lr = selected[key]["selected_lr"]
                out_dir = EXPERIMENTS_ROOT / ds / task / "outputs"
                for seed in SEEDS_FINAL:
                    rid = f"{ds}_{task}_{arch}_lr{lr_tag(lr)}_s{seed}"
                    with open(out_dir / f"{rid}_summary.json", encoding="utf-8") as f:
                        summ = json.load(f)
                    m = summ["metrics"]
                    row = {
                        "dataset": ds,
                        "task": task,
                        "arch": arch,
                        "lr": lr,
                        "seed": seed,
                        "run_id": rid,
                        "duration_s": summ.get("total_duration_s"),
                    }
                    row.update(m)
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "per_run_metrics.csv", index=False)
    return df


def aggregate_summary(df_runs: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "val_macro_f1",
        "test_macro_f1",
        "test_weighted_f1",
        "test_macro_precision",
        "test_macro_recall",
        "test_accuracy",
        "test_micro_f1",
        "test_samples_f1",
        "test_subset_accuracy",
    ]
    agg_rows = []
    for (ds, task, arch), grp in df_runs.groupby(["dataset", "task", "arch"], sort=False):
        row = {
            "dataset": ds,
            "task": task,
            "arch": arch,
            "lr": grp["lr"].iloc[0],
            "n_seeds": len(grp),
        }
        for col in metric_cols:
            if col in grp.columns and grp[col].notna().all():
                row[f"{col}_mean"] = round(float(grp[col].mean()), 4)
                row[f"{col}_std"] = round(float(grp[col].std(ddof=1)), 4)
            else:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
        agg_rows.append(row)
    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(TABLE_DIR / "summary_mean_std.csv", index=False)
    return df_agg


def paired_architecture_comparisons(df_runs: pd.DataFrame) -> pd.DataFrame:
    pairs = [("deberta", "roberta"), ("deberta", "bert"), ("roberta", "bert")]
    rows = []
    for ds in VALID_DATASETS:
        for task in VALID_TASKS:
            sub = df_runs[(df_runs["dataset"] == ds) & (df_runs["task"] == task)]
            piv = sub.pivot(index="seed", columns="arch", values="test_macro_f1")
            for a, b in pairs:
                diff = piv[a] - piv[b]
                wins_a = int((diff > 0).sum())
                rows.append({
                    "dataset": ds,
                    "task": task,
                    "comparison": f"{ARCH_LABELS[a]} - {ARCH_LABELS[b]}",
                    "mean_diff_macro_f1": round(float(diff.mean()), 4),
                    "std_diff": round(float(diff.std(ddof=1)), 4),
                    "wins_first": f"{wins_a}/{len(diff)}",
                })
    df_cmp = pd.DataFrame(rows)
    df_cmp.to_csv(TABLE_DIR / "paired_arch_comparisons.csv", index=False)
    return df_cmp


def aggregate_per_class_and_confusion(selected: dict):
    per_class_all = []
    top_confusions_all = []

    for ds in VALID_DATASETS:
        for task in VALID_TASKS:
            out_dir = EXPERIMENTS_ROOT / ds / task / "outputs"
            cm_sum_by_arch = {}
            for arch in VALID_ARCHS:
                lr = selected[f"{ds}__{task}__{arch}"]["selected_lr"]
                dfs = []
                cms = []
                for seed in SEEDS_FINAL:
                    rid = f"{ds}_{task}_{arch}_lr{lr_tag(lr)}_s{seed}"
                    dfs.append(pd.read_csv(out_dir / f"{rid}_metrics.csv"))
                    cm_df = pd.read_csv(out_dir / f"{rid}_confusion_matrix.csv", index_col=0)
                    cms.append(cm_df)

                cat = pd.concat(dfs, ignore_index=True)
                agg_c = (
                    cat.groupby("class", sort=False)
                    .agg(
                        support=("support", "first"),
                        precision_mean=("precision", "mean"),
                        precision_std=("precision", "std"),
                        recall_mean=("recall", "mean"),
                        recall_std=("recall", "std"),
                        f1_mean=("f1_score", "mean"),
                        f1_std=("f1_score", "std"),
                    )
                    .reset_index()
                )
                agg_c.insert(0, "arch", arch)
                agg_c.insert(0, "task", task)
                agg_c.insert(0, "dataset", ds)
                for c in ("precision_mean", "precision_std", "recall_mean", "recall_std", "f1_mean", "f1_std"):
                    agg_c[c] = agg_c[c].round(4)
                per_class_all.append(agg_c)

                # Confusion matrix (single-label square matrices)
                if cms[0].shape[0] == cms[0].shape[1]:
                    cm_mean = sum(cms) / len(cms)
                    cm_sum_by_arch[arch] = cm_mean
                    cm_mean.round(1).to_csv(TABLE_DIR / f"cm_mean_{ds}_{task}_{arch}.csv")

                    # Top confused off-diagonal pairs
                    classes = list(cm_mean.index)
                    mat = cm_mean.to_numpy()
                    row_sums = mat.sum(axis=1, keepdims=True)
                    norm_mat = np.divide(mat, np.maximum(row_sums, 1), where=row_sums > 0)
                    for i, true_c in enumerate(classes):
                        for j, pred_c in enumerate(classes):
                            if i != j and mat[i, j] > 0:
                                top_confusions_all.append({
                                    "dataset": ds,
                                    "task": task,
                                    "arch": arch,
                                    "true_class": true_c,
                                    "pred_class": pred_c,
                                    "mean_count": round(float(mat[i, j]), 1),
                                    "error_rate_pct": round(float(norm_mat[i, j] * 100), 2),
                                })

            # Plot confusion matrix heatmaps for single-label tasks (all 3 archs side-by-side)
            if cm_sum_by_arch:
                fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
                for ax, arch in zip(axes, VALID_ARCHS):
                    cm_m = cm_sum_by_arch[arch]
                    cm_pct = cm_m.div(cm_m.sum(axis=1), axis=0) * 100.0
                    sns.heatmap(
                        cm_pct,
                        annot=True,
                        fmt=".1f",
                        cmap="Blues",
                        cbar=False,
                        ax=ax,
                        square=True,
                        annot_kws={"size": 8},
                    )
                    ax.set_title(f"{ARCH_LABELS[arch]} (%)")
                    ax.set_xlabel("Predicción")
                    ax.set_ylabel("Real" if arch == "bert" else "")
                    ax.tick_params(axis="x", rotation=45)
                    ax.tick_params(axis="y", rotation=0)
                fig.suptitle(f"Matrices de Confusión Normalizadas (media 5 semillas) — {DS_LABELS[ds]} / {TASK_LABELS[task]}", fontsize=12, weight="bold")
                fig.savefig(FIG_DIR / f"cm_{ds}_{task}.png", dpi=150, bbox_inches="tight")
                plt.close(fig)

    df_pc = pd.concat(per_class_all, ignore_index=True)
    df_pc.to_csv(TABLE_DIR / "per_class_metrics.csv", index=False)

    df_conf = pd.DataFrame(top_confusions_all)
    if not df_conf.empty:
        df_conf = df_conf.sort_values(["dataset", "task", "arch", "mean_count"], ascending=[True, True, True, False])
        df_conf.to_csv(TABLE_DIR / "top_confusions.csv", index=False)
    return df_pc, df_conf


def compute_arch_agreement(selected: dict) -> pd.DataFrame:
    """Calcula acuerdo entre arquitecturas sobre predicciones de test (semilla 42 y promedio 5 semillas)."""
    rows = []
    for ds in VALID_DATASETS:
        for task in VALID_TASKS:
            out_dir = EXPERIMENTS_ROOT / ds / task / "outputs"
            agreements = {("bert", "roberta"): [], ("bert", "deberta"): [], ("roberta", "deberta"): []}
            for seed in SEEDS_FINAL:
                preds = {}
                for arch in VALID_ARCHS:
                    lr = selected[f"{ds}__{task}__{arch}"]["selected_lr"]
                    rid = f"{ds}_{task}_{arch}_lr{lr_tag(lr)}_s{seed}"
                    npz = np.load(out_dir / f"{rid}_predictions.npz")
                    if "thresholds" in npz:
                        preds[arch] = (npz["test_probs"] >= npz["thresholds"][None, :]).astype(int)
                    else:
                        preds[arch] = npz["test_probs"].argmax(axis=1)
                for a, b in agreements:
                    if preds[a].ndim == 1:
                        agreements[(a, b)].append(float((preds[a] == preds[b]).mean()))
                    else:
                        agreements[(a, b)].append(float((preds[a] == preds[b]).all(axis=1).mean()))
            for (a, b), vals in agreements.items():
                rows.append({
                    "dataset": ds,
                    "task": task,
                    "pair": f"{ARCH_LABELS[a]} vs {ARCH_LABELS[b]}",
                    "exact_agreement_mean": round(float(np.mean(vals)) * 100, 2),
                    "exact_agreement_std": round(float(np.std(vals, ddof=1)) * 100, 2),
                })
    df_ag = pd.DataFrame(rows)
    df_ag.to_csv(TABLE_DIR / "architecture_agreement.csv", index=False)
    return df_ag


def plot_comparative_bars(df_agg: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=False, constrained_layout=True)
    palette = {"bert": "#4C72B0", "roberta": "#DD8452", "deberta": "#55A868"}
    for ax, ds in zip(axes, VALID_DATASETS):
        sub = df_agg[df_agg["dataset"] == ds]
        x = np.arange(len(VALID_TASKS))
        w = 0.25
        for i, arch in enumerate(VALID_ARCHS):
            s_arch = sub[sub["arch"] == arch].set_index("task").reindex(VALID_TASKS)
            means = s_arch["test_macro_f1_mean"].to_numpy()
            stds = s_arch["test_macro_f1_std"].to_numpy()
            bars = ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3, label=ARCH_LABELS[arch], color=palette[arch])
            for bar, m in zip(bars, means):
                ax.text(bar.get_x() + bar.get_width() / 2, m + 0.008, f"{m:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(f"{DS_LABELS[ds]} — Test Macro-F1 (Media ± DE, n=5)", fontsize=11, weight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([TASK_LABELS[t] for t in VALID_TASKS])
        ax.set_ylim(0.50, 1.00)
        ax.set_ylabel("Test Macro-F1")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
    fig.savefig(FIG_DIR / "comparative_macro_f1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    selected = load_selected_lrs()
    df_runs = collect_per_run_metrics(selected)
    df_agg = aggregate_summary(df_runs)
    df_cmp = paired_architecture_comparisons(df_runs)
    df_pc, df_conf = aggregate_per_class_and_confusion(selected)
    df_ag = compute_arch_agreement(selected)
    plot_comparative_bars(df_agg)

    print("=== SUMMARY (Test Macro-F1 Mean ± Std, n=5) ===")
    cols = ["dataset", "task", "arch", "lr", "val_macro_f1_mean", "test_macro_f1_mean", "test_macro_f1_std", "test_accuracy_mean", "test_micro_f1_mean"]
    print(df_agg[cols].to_string(index=False))
    print("\n=== PAIRED COMPARISONS ===")
    print(df_cmp.to_string(index=False))
    print("\n=== ARCHITECTURE AGREEMENT (%) ===")
    print(df_ag.to_string(index=False))


if __name__ == "__main__":
    main()
