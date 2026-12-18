"""Fase 4: Preparación y validación de los datasets definitivos.

Genera los seis conjuntos de datos (GoEmotions y Unified Emotions × Sentiments,
Positive Emotions y Negative Emotions) bajo `data/`, manteniendo intactos
`EntrenamientoGoEmotions` y `EntrenamientoUnifiedEmotions`.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXP2_DATA = ROOT / "EntrenamientoUnifiedEmotions" / "data"
OUT_DATA = ROOT / "data" / "prepared"
OUT_DATA.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Utilidades comunes
# ---------------------------------------------------------------------------
def norm_key(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().str.split().str.join(" ")


EMOJI_RE = re.compile(r":[a-z0-9\-]+_[a-z0-9_\-]+:")
QUOTE_MAP = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def normalize_text_ue(s: str) -> str:
    """Normalización de Unified Emotions (EntrenamientoUnifiedEmotions v4_norm)."""
    if "á" in s:
        s = re.sub(r"\s+", " ", s.replace("á", " ")).strip()
    if EMOJI_RE.search(s):
        s = re.sub(r"\s+", " ", EMOJI_RE.sub(" ", s)).strip()
    s = s.translate(QUOTE_MAP)
    t = re.sub(r"\s+([,.;:!?])", r"\1", s)
    t = re.sub(r"(\w)\s+([’'])\s*(\w)", r"\1\2\3", t)
    t = re.sub(r"([“‘])\s+", r"\1", t)
    t = re.sub(r"\s+([”’])", r"\1", t)
    return t.strip()


def check_no_leakage(splits: dict[str, pd.DataFrame], text_col: str = "text") -> dict:
    keys = {name: set(norm_key(df[text_col])) for name, df in splits.items()}
    exact = {name: set(df[text_col]) for name, df in splits.items()}
    pairs = [("train", "validation"), ("train", "test"), ("validation", "test")]
    overlaps = {}
    for a, b in pairs:
        ov_exact = len(exact[a] & exact[b])
        ov_norm = len(keys[a] & keys[b])
        assert ov_exact == 0, f"Fuga exacta entre {a} y {b}: {ov_exact}"
        assert ov_norm == 0, f"Fuga normalizada entre {a} y {b}: {ov_norm}"
        overlaps[f"{a}__{b}"] = {"exact": ov_exact, "normalized": ov_norm}
    return overlaps


def check_intra_duplicates(df: pd.DataFrame, label_col: str) -> dict:
    nk = norm_key(df["text"])
    tmp = pd.DataFrame({"_k": nk, "_y": df[label_col].astype(str)})
    n_dup_rows = int(tmp["_k"].duplicated().sum())
    n_conflict_groups = int((tmp.groupby("_k")["_y"].nunique() > 1).sum())
    return {"duplicate_norm_rows": n_dup_rows, "conflict_norm_groups": n_conflict_groups}


# ---------------------------------------------------------------------------
# 1. Unified Emotions
# ---------------------------------------------------------------------------
def prepare_unified_emotions() -> dict:
    report = {"dataset": "unified_emotions", "tasks": {}}
    splits_raw = {}
    empty_after_norm = {}
    for split_name in ("train", "validation", "test"):
        df = pd.read_csv(
            EXP2_DATA / f"{split_name}.csv",
            dtype=str,
            keep_default_na=False,
            encoding="utf-8",
        )
        df = df.rename(columns={"text": "text_raw"}).copy()
        df["text"] = df["text_raw"].map(normalize_text_ue)
        empty_mask = df["text"].str.strip() == ""
        empty_after_norm[split_name] = int(empty_mask.sum())
        if empty_after_norm[split_name] > 0:
            df = df[~empty_mask].reset_index(drop=True)
        splits_raw[split_name] = df

    # Verificar si normalize_text_ue introdujo alguna colisión entre particiones
    train_keys = set(norm_key(splits_raw["train"]["text"]))
    val_drop = norm_key(splits_raw["validation"]["text"]).isin(train_keys)
    n_val_drop = int(val_drop.sum())
    if n_val_drop > 0:
        splits_raw["validation"] = splits_raw["validation"][~val_drop].reset_index(drop=True)
    val_keys = set(norm_key(splits_raw["validation"]["text"]))
    test_drop = norm_key(splits_raw["test"]["text"]).isin(train_keys | val_keys)
    n_test_drop = int(test_drop.sum())
    if n_test_drop > 0:
        splits_raw["test"] = splits_raw["test"][~test_drop].reset_index(drop=True)

    report["empty_after_norm_removed"] = empty_after_norm
    report["post_norm_cross_split_removed"] = {"validation": n_val_drop, "test": n_test_drop}

    # Definición de las 3 tareas
    pos_emotions = sorted(["anticipation", "joy", "love", "optimism", "surprise", "trust"])
    neg_emotions = sorted(["anger", "disgust", "fear", "guilt", "pessimism", "sadness", "shame"])
    sent_classes = ["negative", "positive"]  # 0=negative, 1=positive

    task_specs = {
        "sentiments": (None, "sentiment", sent_classes),
        "positive_emotions": ("positive", "emotion", pos_emotions),
        "negative_emotions": ("negative", "emotion", neg_emotions),
    }

    for task_name, (sent_filter, target_col, class_list) in task_specs.items():
        label2id = {c: i for i, c in enumerate(class_list)}
        task_dir = OUT_DATA / "unified_emotions" / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        task_splits = {}
        split_stats = {}

        for split_name, df in splits_raw.items():
            sub = df if sent_filter is None else df[df["sentiment"] == sent_filter].copy()
            sub = sub.reset_index(drop=True)
            sub["label_id"] = sub[target_col].map(label2id).astype(int)
            assert sub["label_id"].isna().sum() == 0
            assert set(sub["label_id"].unique()) == set(range(len(class_list))), (
                f"Faltan clases en {task_name}/{split_name}"
            )
            out_cols = ["text", "text_raw", "emotion", "sentiment", "label_id"]
            sub[out_cols].to_parquet(task_dir / f"{split_name}.parquet", index=False)
            task_splits[split_name] = sub

            counts = sub[target_col].value_counts().reindex(class_list, fill_value=0).to_dict()
            split_stats[split_name] = {
                "rows": len(sub),
                "class_counts": {k: int(v) for k, v in counts.items()},
                "intra_duplicates": check_intra_duplicates(sub, target_col),
            }

        overlaps = check_no_leakage(task_splits)
        meta = {
            "dataset": "unified_emotions",
            "task": task_name,
            "problem_type": "single_label_classification",
            "classes": class_list,
            "label2id": label2id,
            "id2label": {i: c for i, c in enumerate(class_list)},
        }
        with open(task_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        report["tasks"][task_name] = {
            "classes": class_list,
            "splits": split_stats,
            "cross_split_overlaps": overlaps,
        }
    return report


# ---------------------------------------------------------------------------
# 2. GoEmotions
# ---------------------------------------------------------------------------
def prepare_goemotions() -> dict:
    emotion_labels = [
        "admiration", "amusement", "anger", "annoyance", "approval", "caring",
        "confusion", "curiosity", "desire", "disappointment", "disapproval",
        "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
        "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
        "remorse", "sadness", "surprise", "neutral",
    ]
    pos_set = {
        "admiration", "amusement", "approval", "caring", "desire", "excitement",
        "gratitude", "joy", "love", "optimism", "pride", "relief",
    }
    neg_set = {
        "anger", "annoyance", "disappointment", "disapproval", "disgust",
        "embarrassment", "fear", "grief", "nervousness", "remorse", "sadness",
    }
    amb_set = {"confusion", "curiosity", "realization", "surprise"}
    neu_set = {"neutral"}

    pos_list = sorted(pos_set)
    neg_list = sorted(neg_set)

    splits_pq = {
        "train": "simplified/train-00000-of-00001.parquet",
        "validation": "simplified/validation-00000-of-00001.parquet",
        "test": "simplified/test-00000-of-00001.parquet",
    }

    def classify_polarity(lbl_ids) -> str:
        names = {emotion_labels[int(i)] for i in lbl_ids}
        has_pos = bool(names & pos_set)
        has_neg = bool(names & neg_set)
        has_amb = bool(names & amb_set)
        has_neu = bool(names & neu_set)
        if has_pos and not has_neg and not has_amb and not has_neu:
            return "pure_pos"
        if has_neg and not has_pos and not has_amb and not has_neu:
            return "pure_neg"
        if has_pos and has_neg:
            return "mixed_pos_neg"
        if has_pos and not has_neg:
            return "pos_plus_amb_or_neu"
        if has_neg and not has_pos:
            return "neg_plus_amb_or_neu"
        if has_amb:
            return "only_amb_or_amb_neu"
        return "only_neu"

    report = {"dataset": "goemotions", "filtering_summary": {}, "leakage_removed": {}, "tasks": {}}
    raw_splits = {}
    for split_name, rel_path in splits_pq.items():
        df = pd.read_parquet("hf://datasets/google-research-datasets/go_emotions/" + rel_path)
        df = df.dropna(subset=["text", "labels"]).copy()
        df = df[df["text"].apply(lambda x: isinstance(x, str) and len(x.strip()) > 0)].copy()
        df["labels_orig"] = df["labels"].apply(lambda x: [int(v) for v in x])
        df["polarity_cat"] = df["labels_orig"].apply(classify_polarity)
        cat_counts = df["polarity_cat"].value_counts().to_dict()
        report["filtering_summary"][split_name] = {
            "raw_rows": len(df),
            "categories": {k: int(v) for k, v in cat_counts.items()},
        }
        # GE-1 Opción A: solo pure_pos y pure_neg
        pure = df[df["polarity_cat"].isin(["pure_pos", "pure_neg"])].copy().reset_index(drop=True)
        pure["sentiment"] = np.where(pure["polarity_cat"] == "pure_pos", "positive", "negative")
        raw_splits[split_name] = pure

    # GE-2 Opción A: eliminar fugas entre particiones (validation vs train; test vs train+validation)
    train_keys = set(norm_key(raw_splits["train"]["text"]))
    val_leak = norm_key(raw_splits["validation"]["text"]).isin(train_keys)
    n_val_leak = int(val_leak.sum())
    raw_splits["validation"] = raw_splits["validation"][~val_leak].reset_index(drop=True)

    val_keys = set(norm_key(raw_splits["validation"]["text"]))
    test_leak = norm_key(raw_splits["test"]["text"]).isin(train_keys | val_keys)
    n_test_leak = int(test_leak.sum())
    raw_splits["test"] = raw_splits["test"][~test_leak].reset_index(drop=True)
    report["leakage_removed"] = {"validation": n_val_leak, "test": n_test_leak}

    # 3 tareas
    # 1) Sentiments (binaria single-label)
    sent_classes = ["negative", "positive"]
    sent_l2i = {"negative": 0, "positive": 1}
    sent_dir = OUT_DATA / "goemotions" / "sentiments"
    sent_dir.mkdir(parents=True, exist_ok=True)
    sent_splits = {}
    sent_stats = {}
    for split_name, df in raw_splits.items():
        sub = df.copy()
        sub["label_id"] = sub["sentiment"].map(sent_l2i).astype(int)
        sub[["text", "id", "sentiment", "label_id"]].to_parquet(sent_dir / f"{split_name}.parquet", index=False)
        sent_splits[split_name] = sub
        counts = sub["sentiment"].value_counts().reindex(sent_classes, fill_value=0).to_dict()
        sent_stats[split_name] = {
            "rows": len(sub),
            "class_counts": {k: int(v) for k, v in counts.items()},
            "intra_duplicates": check_intra_duplicates(sub, "sentiment"),
        }
    with open(sent_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset": "goemotions",
            "task": "sentiments",
            "problem_type": "single_label_classification",
            "classes": sent_classes,
            "label2id": sent_l2i,
            "id2label": {0: "negative", 1: "positive"},
        }, f, indent=2)
    report["tasks"]["sentiments"] = {
        "classes": sent_classes,
        "splits": sent_stats,
        "cross_split_overlaps": check_no_leakage(sent_splits),
    }

    # 2) Positive Emotions y 3) Negative Emotions (multietiqueta)
    for task_name, sent_val, class_list in [
        ("positive_emotions", "positive", pos_list),
        ("negative_emotions", "negative", neg_list),
    ]:
        l2i = {c: i for i, c in enumerate(class_list)}
        task_dir = OUT_DATA / "goemotions" / task_name
        task_dir.mkdir(parents=True, exist_ok=True)
        task_splits = {}
        split_stats = {}

        for split_name, df in raw_splits.items():
            sub = df[df["sentiment"] == sent_val].copy().reset_index(drop=True)
            sub["labels"] = sub["labels_orig"].apply(
                lambda ids: sorted({l2i[emotion_labels[i]] for i in ids})
            )
            sub["label_names"] = sub["labels"].apply(lambda ids: [class_list[i] for i in ids])
            assert all(len(x) >= 1 for x in sub["labels"]), f"Fila sin etiquetas en {task_name}/{split_name}"

            sub[["text", "id", "labels", "label_names"]].to_parquet(task_dir / f"{split_name}.parquet", index=False)
            task_splits[split_name] = sub

            exploded = sub["label_names"].explode().value_counts().reindex(class_list, fill_value=0).to_dict()
            assert all(v > 0 for v in exploded.values()), f"Clase sin soporte en {task_name}/{split_name}: {exploded}"
            split_stats[split_name] = {
                "rows": len(sub),
                "total_label_occurrences": int(sum(exploded.values())),
                "labels_per_text": round(sum(exploded.values()) / len(sub), 3),
                "class_counts": {k: int(v) for k, v in exploded.items()},
                "intra_duplicates": check_intra_duplicates(sub, "labels"),
            }

        with open(task_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump({
                "dataset": "goemotions",
                "task": task_name,
                "problem_type": "multi_label_classification",
                "classes": class_list,
                "label2id": l2i,
                "id2label": {i: c for i, c in enumerate(class_list)},
            }, f, indent=2)
        report["tasks"][task_name] = {
            "classes": class_list,
            "splits": split_stats,
            "cross_split_overlaps": check_no_leakage(task_splits),
        }

    return report


def main():
    ue_report = prepare_unified_emotions()
    ge_report = prepare_goemotions()
    full_report = {"unified_emotions": ue_report, "goemotions": ge_report}
    report_path = OUT_DATA / "preparation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)
    print(f"Datasets generados y validados correctamente. Reporte en: {report_path}")


if __name__ == "__main__":
    main()
