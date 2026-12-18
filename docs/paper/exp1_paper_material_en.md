# Technical and Experimental Material for the Scientific Paper — Experiment 1 (GoEmotions, 28 classes)

> **Purpose:** Structured technical document for [`EntrenamientoGoEmotions`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions) (general multi-label emotion classification on **GoEmotions**), maintaining a strict separation between **observed facts**, **interpretation**, and **conclusions**.

---

## 1. Dataset Description and Preprocessing

- **Source:** `google-research-datasets/go_emotions` (`simplified` configuration), 54,263 English Reddit comments annotated with **28 categories** (27 emotions + `neutral`).
- **Task formulation:** **Multi-label classification**, where each text may carry zero, one, or multiple simultaneous labels (average ~`1.18` labels/text in training).
- **Official splits used:**
  - `train`: **43,410** texts
  - `validation`: **5,426** texts
  - `test`: **5,427** texts
- **Class imbalance:** Strong imbalance (~`185:1` between `neutral` with `14,219` training occurrences and `grief` with `77`). Nine rare classes (`desire`, `disgust`, `embarrassment`, `fear`, `grief`, `nervousness`, `pride`, `relief`, `remorse`) hit the `pos_weight = 50` cap.

---

## 2. Experimental Methodology, Architectures, and Configurations

- **Architectures evaluated:** `bert-base-uncased` (BERT), `roberta-base` (RoBERTa), and `microsoft/deberta-v3-base` (DeBERTa v3).
- **Common protocol (`GoEmotions_english_v4_lr_study.ipynb`):**
  - `max_length = 64`, `batch_size = 32` (dynamic padding to a multiple of `8`).
  - `FP32` model weights, AMP (`fp16=True`) with `TF32` enabled on GPU (`NVIDIA GeForce RTX 4070`).
  - Maximum `8` epochs, `EarlyStoppingCallback(patience=2)` monitoring `val_macro_f1`, `cosine` scheduler, `warmup_steps = 300`, `weight_decay = 0.01`.
  - Explicit best-checkpoint restoration via `restore_best_checkpoint()`.
  - **Loss function:** `BCEWithLogitsLoss` with `pos_weight = min(N_neg / N_pos, 50.0)`.
  - **Threshold tuning:** Per-class grid search on validation over 37 values in `[0.05, 0.95]` (step `0.025`) maximizing per-class F1.
- **Learning-rate search:** Common grid `[1e-5, 2e-5, 3e-5, 5e-5]` over seeds `[42, 43]`, using a parsimony rule against the `2e-5` baseline. Selected values: **BERT `2e-5`**, **RoBERTa `5e-5`**, **DeBERTa v3 `5e-5`**.
- **Extended RoBERTa study (`GoEmotions_english_v5_roberta_lr_epochs.ipynb`):** Evaluated higher learning rates (`7e-5`, `1e-4`) and `12` epochs (`n=3`).

---

## 3. Experimental Results (Observed Facts)

> Source tables in [`lr_study_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/lr_study/outputs/lr_study_summary.csv), [`comparative_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/lr_study/outputs/comparative_summary.csv), and [`lr_epochs_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/roberta_lr_epochs/outputs/lr_epochs_summary.csv).

### 3.1. Final multi-seed comparison (`n = 5`, seeds `42..46`)

| Model | LR | Val Macro-F1 | Test Macro-F1 | Test Micro-F1 | Test Weighted-F1 | Test Samples-F1 | Test Macro P / R |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BERT** | `2e-5` | `0.5361 ± 0.0043` | `0.5147 ± 0.0025` | `0.5851 ± 0.0017` | `0.5903 ± 0.0010` | `0.6070 ± 0.0029` | `0.4848 / 0.5802` |
| **DeBERTa v3** | `5e-5` | `0.5424 ± 0.0033` | `0.5206 ± 0.0042` | `0.5877 ± 0.0040` | `0.5952 ± 0.0019` | `0.6106 ± 0.0034` | `0.4716 / 0.6009` |
| **RoBERTa** | `5e-5` | **`0.5486 ± 0.0050`** | **`0.5302 ± 0.0058`** | **`0.5922 ± 0.0027`** | **`0.5971 ± 0.0032`** | **`0.6139 ± 0.0031`** | `0.4905 / 0.6007` |

### 3.2. Learning-rate search and extended RoBERTa study
- In the LR search (`lr_study_summary.csv`): BERT achieved its best balance at `2e-5` (`0.5147 ± 0.0025` test); DeBERTa v3 reached `0.5243 ± 0.0082` at `3e-5` and `0.5206 ± 0.0042` at `5e-5` (selected on validation `0.5424`); RoBERTa improved monotonically up to `5e-5` (`0.5302 ± 0.0058`).
- In `roberta_lr_epochs` (`n=3` seeds): increasing training to `12` epochs lowered Test Macro-F1 across all LRs (`0.5148 ± 0.0103` at `5e-5`, `0.5161 ± 0.0036` at `7e-5`, `0.5166 ± 0.0037` at `1e-4`), and `7e-5` / `1e-4` at `8` epochs (`0.5233` / `0.5226`) did not surpass the `5e-5`, `8`-epoch reference (`0.5302`).

---

## 4. Discussion, Limitations, and Conclusions

- **Model hierarchy:** **RoBERTa** achieved the best overall performance on 28-class GoEmotions, outperforming BERT by `+0.0155` and DeBERTa v3 by `+0.0096` Test Macro-F1.
- **Per-architecture LR sensitivity:** Using a single fixed LR (`2e-5`) penalizes RoBERTa (`0.5241`) and DeBERTa v3 (`0.5200`), whereas `5e-5` unlocks their peak performance.
- **Limitations:** Severe class imbalance (`185:1`), use of official splits without cross-split deduplication (~94 overlapping texts identified later in Phase 3), and seed variability (`±0.0058` for RoBERTa).

---

## 5. Reproducibility

- **Main notebooks:** [`GoEmotions_english_v4_lr_study.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/GoEmotions_english_v4_lr_study.ipynb) and [`GoEmotions_english_v5_roberta_lr_epochs.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/GoEmotions_english_v5_roberta_lr_epochs.ipynb).
- **Configs and artifacts:** [`experiments/lr_study/config.json`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/lr_study/config.json) and [`experiments/roberta_lr_epochs/config.json`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/roberta_lr_epochs/config.json).
