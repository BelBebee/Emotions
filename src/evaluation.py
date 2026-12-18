"""Métricas, optimización de umbrales (multietiqueta) y guardado de resultados."""

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
)

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.025), 3)
DEFAULT_THRESHOLD = 0.5


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def make_compute_metrics(problem_type: str):
    if problem_type == "single_label_classification":
        def compute_metrics(pred):
            logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
            y_pred = np.argmax(logits, axis=1)
            y_true = pred.label_ids.astype(int)
            return {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            }
        return compute_metrics

    def compute_metrics(pred):
        logits = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        y_pred = (sigmoid(logits) >= 0.5).astype(int)
        y_true = pred.label_ids.astype(int)
        return {
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        }
    return compute_metrics


def optimize_thresholds(val_probs: np.ndarray, val_labels: np.ndarray, classes: List[str]) -> dict:
    thresholds = {}
    for i, name in enumerate(classes):
        y = val_labels[:, i].astype(int)
        if y.sum() == 0:
            thresholds[name] = DEFAULT_THRESHOLD
            continue
        preds = (val_probs[:, i][:, None] >= THRESHOLD_GRID[None, :]).astype(int)
        tp = (preds * y[:, None]).sum(0)
        fp = preds.sum(0) - tp
        fn = y.sum() - tp
        den = 2 * tp + fp + fn
        f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
        best = int(np.argmax(f1))
        thresholds[name] = float(THRESHOLD_GRID[best])
    return thresholds


def evaluate_and_save(
    out_dir: Path,
    run_id: str,
    problem_type: str,
    classes: List[str],
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    test_probs: np.ndarray,
    test_labels: np.ndarray,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / f"{run_id}_predictions.npz"
    metrics_csv_path = out_dir / f"{run_id}_metrics.csv"
    cm_csv_path = out_dir / f"{run_id}_confusion_matrix.csv"

    if problem_type == "single_label_classification":
        np.savez_compressed(
            pred_path,
            val_probs=val_probs,
            val_labels=val_labels,
            test_probs=test_probs,
            test_labels=test_labels,
        )
        val_pred = val_probs.argmax(axis=1)
        test_pred = test_probs.argmax(axis=1)

        label_indices = list(range(len(classes)))
        report_dict = classification_report(
            test_labels, test_pred, labels=label_indices, target_names=classes, output_dict=True, zero_division=0
        )
        rows = [
            {
                "class": c,
                "precision": round(float(report_dict[c]["precision"]), 4),
                "recall": round(float(report_dict[c]["recall"]), 4),
                "f1_score": round(float(report_dict[c]["f1-score"]), 4),
                "support": int(report_dict[c]["support"]),
            }
            for c in classes
        ]
        pd.DataFrame(rows).to_csv(metrics_csv_path, index=False)

        cm = confusion_matrix(test_labels, test_pred, labels=label_indices)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(cm_csv_path)

        summary = {
            "val_accuracy": round(float(accuracy_score(val_labels, val_pred)), 4),
            "val_macro_f1": round(float(f1_score(val_labels, val_pred, average="macro", zero_division=0)), 4),
            "test_accuracy": round(float(accuracy_score(test_labels, test_pred)), 4),
            "test_macro_f1": round(float(f1_score(test_labels, test_pred, average="macro", zero_division=0)), 4),
            "test_weighted_f1": round(float(f1_score(test_labels, test_pred, average="weighted", zero_division=0)), 4),
            "test_macro_precision": round(float(precision_score(test_labels, test_pred, average="macro", zero_division=0)), 4),
            "test_macro_recall": round(float(recall_score(test_labels, test_pred, average="macro", zero_division=0)), 4),
        }
    else:
        opt_th = optimize_thresholds(val_probs, val_labels, classes)
        th_array = np.array([opt_th[c] for c in classes], dtype=np.float32)
        np.savez_compressed(
            pred_path,
            val_probs=val_probs,
            val_labels=val_labels,
            test_probs=test_probs,
            test_labels=test_labels,
            thresholds=th_array,
        )
        val_pred = (val_probs >= th_array[None, :]).astype(int)
        test_pred = (test_probs >= th_array[None, :]).astype(int)

        report_dict = classification_report(
            test_labels, test_pred, target_names=classes, output_dict=True, zero_division=0
        )
        cm = multilabel_confusion_matrix(test_labels, test_pred)
        rows = [
            {
                "class": c,
                "threshold": opt_th[c],
                "precision": round(float(report_dict[c]["precision"]), 4),
                "recall": round(float(report_dict[c]["recall"]), 4),
                "f1_score": round(float(report_dict[c]["f1-score"]), 4),
                "support": int(report_dict[c]["support"]),
                "tp": int(cm[i, 1, 1]),
                "fp": int(cm[i, 0, 1]),
                "fn": int(cm[i, 1, 0]),
                "tn": int(cm[i, 0, 0]),
            }
            for i, c in enumerate(classes)
        ]
        pd.DataFrame(rows).to_csv(metrics_csv_path, index=False)
        pd.DataFrame(rows)[["class", "tp", "fp", "fn", "tn"]].to_csv(cm_csv_path, index=False)

        summary = {
            "val_macro_f1": round(float(f1_score(val_labels, val_pred, average="macro", zero_division=0)), 4),
            "test_macro_f1": round(float(f1_score(test_labels, test_pred, average="macro", zero_division=0)), 4),
            "test_micro_f1": round(float(f1_score(test_labels, test_pred, average="micro", zero_division=0)), 4),
            "test_weighted_f1": round(float(f1_score(test_labels, test_pred, average="weighted", zero_division=0)), 4),
            "test_samples_f1": round(float(f1_score(test_labels, test_pred, average="samples", zero_division=0)), 4),
            "test_macro_precision": round(float(precision_score(test_labels, test_pred, average="macro", zero_division=0)), 4),
            "test_macro_recall": round(float(recall_score(test_labels, test_pred, average="macro", zero_division=0)), 4),
            "test_subset_accuracy": round(float(accuracy_score(test_labels, test_pred)), 4),
        }

    return {
        "metrics": summary,
        "predictions_path": str(pred_path),
        "metrics_csv_path": str(metrics_csv_path),
        "confusion_matrix_path": str(cm_csv_path),
    }
