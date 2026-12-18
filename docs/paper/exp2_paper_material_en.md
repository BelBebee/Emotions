# Technical and Experimental Material for the Scientific Paper — Experiment 2 (Unified Emotions, 13 classes)

> **Purpose:** Structured technical document for [`EntrenamientoUnifiedEmotions`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions) (general multi-class emotion classification on **Unified Emotions**), maintaining a strict separation between **observed facts**, **interpretation**, and **conclusions**.

---

## 1. Dataset Description and Preprocessing

- **Source:** [`unified_emotions_v1.0.0.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/data/unified_emotions_v1.0.0.csv), **65,004** English texts annotated with **13 mutually exclusive emotion classes** (~5,000 samples per class: `anger`, `anticipation`, `disgust`, `fear`, `guilt`, `joy`, `love`, `optimism`, `pessimism`, `sadness`, `shame`, `surprise`, `trust`).
- **Leak-free splitting (`data_preparation.ipynb`):** `StratifiedGroupKFold(n_splits=10)` grouped by normalized text `_key`: `train` (**52,002**, 80%), `validation` (**6,501**, 10%), and `test` (**6,501**, 10%), with **0 cross-split leakage**.
- **Original vs. normalized text:** The main study ran on original text (`lr_study_unified`), alongside a normalized-text replication (`lr_study_unified_norm`) using `normalize_text` to strip source markers (`á`, `:emoji_name:`, tokenized spacing) and prevent superficial shortcuts.

---

## 2. Experimental Methodology, Architectures, and Configurations

- **Architectures evaluated:** `bert-base-uncased` (BERT), `roberta-base` (RoBERTa), and `microsoft/deberta-v3-base` (DeBERTa v3).
- **Common protocol (`Unified_emotions_english_v4_lr_study_128_5seeds.ipynb`):**
  - `max_length = 128` (plus earlier `256`-token runs with `GRAD_ACCUM = {("deberta", 256): 2}`), `batch_size = 32`.
  - Unweighted `CrossEntropyLoss` (balanced classes), `argmax`, max `8` epochs, `EarlyStoppingCallback(patience=2)` on `val_macro_f1`, `cosine` scheduler, `warmup_steps = 300`, `weight_decay = 0.01`, AMP `fp16=True` + `restore_best_checkpoint()`.
- **Learning-rate search (`n=2` search, `n=5` final seeds `42..46`):**
  - Explored grid: `[2e-5, 3e-5, 5e-5, 7e-5, 1e-4]`.
  - Selected values in `lr_study_unified`: **BERT `1e-4`**, **RoBERTa `7e-5`**, **DeBERTa v3 `1e-4`**.

---

## 3. Experimental Results (Observed Facts)

> Source tables in [`comparative_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/experiments/lr_study_unified/outputs/comparative_summary.csv), [`lr_study_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/experiments/lr_study_unified/outputs/lr_study_summary.csv), [`lr_study_unified_norm/outputs/comparative_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/experiments/lr_study_unified_norm/outputs/comparative_summary.csv), and [`ensembles.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/experiments/lr_study_unified/outputs/ensembles.csv).

### 3.1. Final multi-seed comparison (`128` tokens, `n = 5`, original vs. normalized text)

| Model | LR (orig.) | Test Macro-F1 (Original) | Test Accuracy (Original) | Test Macro-F1 (Normalized) | Acc >100 words (Orig.) |
|---|---:|---:|---:|---:|---:|
| **BERT** | `1e-4` | `0.7957 ± 0.0046` | `0.7963 ± 0.0047` | `0.7942 ± 0.0024` | `0.6431 ± 0.0092` |
| **RoBERTa** | `7e-5` | `0.7920 ± 0.0025` | `0.7929 ± 0.0022` | `0.7838 ± 0.0050` | `0.6243 ± 0.0170` |
| **DeBERTa v3** | `1e-4` | **`0.8014 ± 0.0014`** | **`0.8018 ± 0.0018`** | **`0.7964 ± 0.0022`** | `0.6387 ± 0.0272` |

### 3.2. Effect of Learning Rate, text normalization, and ensembles
- **LR impact:** Moving from `2e-5` to `5e-5`/`1e-4` improved Test Macro-F1 in `5/5` seeds across all three architectures: BERT (`0.7794 → 0.7957`), RoBERTa (`0.7805 → 0.7920`), and DeBERTa v3 (`0.7803 → 0.8014`).
- **Normalization effect (`global_comparison.csv`):** Stripping source markers reduced performance for RoBERTa (`-0.0082`, 95% CI `[-0.0121, -0.0041]`) and DeBERTa v3 (`-0.0050`, 95% CI `[-0.0090, -0.0014]`) at their final LRs, showing they exploited formatting shortcuts more than BERT (`-0.0014`).
- **Ensembles (`ensembles.csv`, original text):** Averaging 5 seeds raises Macro-F1 to `0.8102` (BERT), `0.8123` (RoBERTa), and `0.8215` (DeBERTa v3); averaging the 3 architectures reaches `0.8187 ± 0.0031`, and all 15 runs combined reach **`0.8283`**.

---

## 4. Discussion, Limitations, and Conclusions

- **Model hierarchy:** **DeBERTa v3** is the strongest architecture on 13-class Unified Emotions on both original (`0.8014 ± 0.0014`) and normalized (`0.7964 ± 0.0022`) text.
- **Importance of normalization:** Without removing superficial markers (`á`, emojis, tokenized spacing), RoBERTa and DeBERTa v3 achieve spurious gains.
- **Limitations:** Long texts (>100 words, truncated at `128` tokens) show lower accuracy (`~62–64%`), and intra-split duplicate texts with conflicting labels impose a performance ceiling.

---

## 5. Reproducibility

- **Main notebooks:** [`data_preparation.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/data_preparation.ipynb), [`Unified_emotions_english_v4_lr_study_128_5seeds.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/Unified_emotions_english_v4_lr_study_128_5seeds.ipynb), [`Unified_emotions_english_v4_lr_study_128_5seeds_normalized.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/Unified_emotions_english_v4_lr_study_128_5seeds_normalized.ipynb), and [`Comparison_original_vs_normalised.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/Comparison_original_vs_normalised.ipynb).
