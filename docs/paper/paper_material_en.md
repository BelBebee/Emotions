# Technical and Experimental Material for the Scientific Paper (Phase 9)

> **Purpose:** Structured master document prepared for drafting the *Datasets*, *Methodology*, *Experimental Setup*, *Results*, *Error Analysis*, *Discussion*, *Limitations*, *Conclusions*, and *Reproducibility* sections of the scientific paper, maintaining a strict separation between **observed results**, **interpretation**, and **conclusions**.

---

## 1. Dataset Description and Preprocessing

The study independently evaluates two English emotion corpora with complementary formulations: **GoEmotions** (multi-label, imbalanced, short Reddit comments) and **Unified Emotions** (mutually exclusive multi-class, balanced, multi-source texts).

### 1.1. GoEmotions (pure polarity and leakage removal)
- **Source:** `google-research-datasets/go_emotions` (`simplified` configuration, 54,263 original comments: `train` 43,410, `validation` 5,426, `test` 5,427).
- **Polarity taxonomy (Demszky et al., 2020):**
  - **Positive (12):** `admiration`, `amusement`, `approval`, `caring`, `desire`, `excitement`, `gratitude`, `joy`, `love`, `optimism`, `pride`, `relief`.
  - **Negative (11):** `anger`, `annoyance`, `disappointment`, `disapproval`, `disgust`, `embarrassment`, `fear`, `grief`, `nervousness`, `remorse`, `sadness`.
  - **Ambiguous (4) and Neutral (1):** `confusion`, `curiosity`, `realization`, `surprise`, `neutral`.
- **Pure-polarity filtering:** Only samples whose labels belong entirely to the positive set (`pure_pos`) or the negative set (`pure_neg`) were retained, excluding `only_neu` (16,021), `only_amb_or_amb_neu` (5,190), `pos_plus_amb_or_neu` (1,690), `neg_plus_amb_or_neu` (1,102), and `mixed_pos_neg` (1,023).
- **Cross-split leakage control:** After text normalization (`lowercase + collapsed whitespace`), `34` texts in `validation` and `33` in `test` that appeared in earlier splits were detected and removed, ensuring **0 exact and 0 normalized overlaps**.

### 1.2. Unified Emotions (normalization and leak-free splitting)
- **Source:** [`unified_emotions_v1.0.0.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/data/unified_emotions_v1.0.0.csv) (65,004 samples, 13 balanced emotions ~5,000/class).
- **Native polarity mapping:**
  - **Positive (6 classes, 30,003):** `anticipation`, `joy`, `love`, `optimism`, `surprise`, `trust`.
  - **Negative (7 classes, 35,001):** `anger`, `disgust`, `fear`, `guilt`, `pessimism`, `sadness`, `shame`.
- **Normalization (`normalize_text_ue`):** Removal of source markers (`á`, `:emoji_name:`), quote unification, and tokenized-spacing correction to prevent superficial shortcuts. `2` empty texts in `train` and `35` (`validation`) + `28` (`test`) post-normalization collisions were discarded, preserving **0 cross-split leakage**.

### 1.3. Quantitative summary of the 6 final datasets

| Dataset | Task | Formulation | Classes | Train | Validation | Test | Total | Leakage |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **GoEmotions** | `sentiments` | Binary (`single_label`) | 2 | 23,349 | 2,921 | 2,900 | **29,170** | 0 |
| **GoEmotions** | `positive_emotions` | Multi-label (`multi_label`) | 12 | 15,216 | 1,911 | 1,833 | **18,960** | 0 |
| **GoEmotions** | `negative_emotions` | Multi-label (`multi_label`) | 11 | 8,133 | 1,010 | 1,067 | **10,210** | 0 |
| **Unified Emotions** | `sentiments` | Binary (`single_label`) | 2 | 52,000 | 6,466 | 6,473 | **64,939** | 0 |
| **Unified Emotions** | `positive_emotions` | Multi-class (`single_label`) | 6 | 24,000 | 2,992 | 2,986 | **29,978** | 0 |
| **Unified Emotions** | `negative_emotions` | Multi-class (`single_label`) | 7 | 28,000 | 3,474 | 3,487 | **34,961** | 0 |

---

## 2. Experimental Methodology, Architectures, and Configurations

### 2.1. Evaluated architectures
1. **BERT:** `bert-base-uncased`
2. **RoBERTa:** `roberta-base`
3. **DeBERTa v3:** `microsoft/deberta-v3-base`

### 2.2. Common training protocol
- **Precision and hardware:** Model weights in `FP32`, mixed-precision training AMP (`fp16=True`) with `TF32` enabled on GPU (`NVIDIA GeForce RTX 4070`).
- **Maximum sequence length (`max_length`):** `64` tokens for GoEmotions; `128` tokens for Unified Emotions. Dynamic per-batch padding to a multiple of `8`.
- **Optimizer and schedule:** AdamW, `batch_size = 32`, maximum `8` epochs, `lr_scheduler_type = "cosine"`, `warmup_steps = 300`, `weight_decay = 0.01`, `EarlyStoppingCallback(patience=2)` monitoring `val_macro_f1`.
- **Best-checkpoint restoration:** `restore_best_checkpoint()` via `from_pretrained` + `load_state_dict(..., strict=True)` to prevent skipped `LayerNorm` weights in `transformers 5.17.0`.
- **Loss functions and decision rules:**
  - *Sentiments* (Unified Emotions): standard `CrossEntropyLoss` + `argmax`.
  - *Sentiments* (GoEmotions, `1.87:1` imbalance): class-weighted `CrossEntropyLoss` + `argmax`.
  - *Positive/Negative Emotions* (Unified Emotions): standard `CrossEntropyLoss` + `argmax`.
  - *Positive/Negative Emotions* (GoEmotions): `BCEWithLogitsLoss` with `pos_weight = min(N_neg / N_pos, 50.0)` and per-class threshold optimization on validation over a 37-point grid `[0.05, 0.95]` (step `0.025`).

### 2.3. Learning-Rate Optimization and Seeds
- **Explored grids (search seeds `[42, 43]`, `val_macro_f1` criterion):**
  - GoEmotions: `[1e-5, 2e-5, 3e-5, 5e-5]`
  - Unified Emotions: `[2e-5, 3e-5, 5e-5, 7e-5]`
- **Final seeds:** `[42, 43, 44, 45, 46]` (5 seeds per combination = **90 final training runs**).
- **Selected learning rates (`selected_lrs.json`):**

| Dataset | Task | BERT | RoBERTa | DeBERTa v3 |
|---|---|---:|---:|---:|
| **GoEmotions** | `sentiments` | `1e-5` | `1e-5` | `2e-5` |
| **GoEmotions** | `positive_emotions` | `2e-5` | `1e-5` | `5e-5` |
| **GoEmotions** | `negative_emotions` | `1e-5` | `1e-5` | `3e-5` |
| **Unified Emotions** | `sentiments` | `5e-5` | `3e-5` | `5e-5` |
| **Unified Emotions** | `positive_emotions` | `7e-5` | `7e-5` | `7e-5` |
| **Unified Emotions** | `negative_emotions` | `5e-5` | `5e-5` | `5e-5` |

---

## 3. Experimental Results (Observed Facts)

> Full source tables in [`results/analysis/tables/`](file:///c:/Users/bel/Desktop/GIM/Emociones/results/analysis/tables/summary_mean_std.csv) and figures in [`results/analysis/figures/`](file:///c:/Users/bel/Desktop/GIM/Emociones/results/analysis/figures/comparative_macro_f1.png).

### 3.1. Main comparative table (Test, Mean ± SD, $n=5$)

| Dataset | Task | Architecture | Test Macro-F1 | Test Weighted-F1 | Test Acc / Micro-F1 |
|---|---|---|---:|---:|---:|
| **GoEmotions** | `sentiments` | BERT | **`0.9180 ± 0.0019`** | `0.9237 ± 0.0018` | Acc: `0.9235 ± 0.0018` |
| **GoEmotions** | `sentiments` | RoBERTa | `0.9175 ± 0.0014` | `0.9232 ± 0.0013` | Acc: `0.9232 ± 0.0013` |
| **GoEmotions** | `sentiments` | DeBERTa v3 | `0.9167 ± 0.0032` | `0.9221 ± 0.0031` | Acc: `0.9221 ± 0.0031` |
| **GoEmotions** | `positive_emotions` | BERT | `0.6779 ± 0.0048` | `0.7610 ± 0.0047` | Micro: `0.7618 ± 0.0043` |
| **GoEmotions** | `positive_emotions` | RoBERTa | **`0.6783 ± 0.0059`** | **`0.7619 ± 0.0045`** | Micro: **`0.7627 ± 0.0041`** |
| **GoEmotions** | `positive_emotions` | DeBERTa v3 | `0.6693 ± 0.0075` | `0.7538 ± 0.0074` | Micro: `0.7549 ± 0.0067` |
| **GoEmotions** | `negative_emotions` | BERT | `0.5899 ± 0.0171` | `0.6061 ± 0.0121` | Micro: `0.6030 ± 0.0131` |
| **GoEmotions** | `negative_emotions` | RoBERTa | **`0.5969 ± 0.0145`** | **`0.6130 ± 0.0121`** | Micro: **`0.6083 ± 0.0108`** |
| **GoEmotions** | `negative_emotions` | DeBERTa v3 | `0.5809 ± 0.0105` | `0.6054 ± 0.0097` | Micro: `0.6046 ± 0.0094` |
| **Unified Emotions** | `sentiments` | BERT | `0.9233 ± 0.0029` | `0.9237 ± 0.0028` | Acc: `0.9237 ± 0.0028` |
| **Unified Emotions** | `sentiments` | RoBERTa | `0.9257 ± 0.0023` | `0.9261 ± 0.0023` | Acc: `0.9261 ± 0.0023` |
| **Unified Emotions** | `sentiments` | DeBERTa v3 | **`0.9304 ± 0.0013`** | **`0.9307 ± 0.0013`** | Acc: **`0.9307 ± 0.0013`** |
| **Unified Emotions** | `positive_emotions` | BERT | **`0.8371 ± 0.0047`** | **`0.8375 ± 0.0047`** | Acc: **`0.8375 ± 0.0047`** |
| **Unified Emotions** | `positive_emotions` | RoBERTa | `0.8272 ± 0.0039` | `0.8284 ± 0.0038` | Acc: `0.8286 ± 0.0038` |
| **Unified Emotions** | `positive_emotions` | DeBERTa v3 | `0.8369 ± 0.0050` | `0.8373 ± 0.0050` | Acc: `0.8374 ± 0.0050` |
| **Unified Emotions** | `negative_emotions` | BERT | `0.8318 ± 0.0050` | `0.8316 ± 0.0050` | Acc: `0.8316 ± 0.0050` |
| **Unified Emotions** | `negative_emotions` | RoBERTa | `0.8288 ± 0.0063` | `0.8288 ± 0.0063` | Acc: `0.8288 ± 0.0063` |
| **Unified Emotions** | `negative_emotions` | DeBERTa v3 | **`0.8386 ± 0.0052`** | **`0.8383 ± 0.0053`** | Acc: **`0.8382 ± 0.0052`** |

### 3.2. Per-class results and error analysis
- **Inter-architecture agreement:** `94.3–95.0%` on *Sentiments* (both corpora), `86.2–88.2%` on *Unified Emotions* (`positive`/`negative`), `74.7–78.2%` on `goemotions/positive_emotions`, and `50.8–57.7%` on `goemotions/negative_emotions`.
- **Lowest-F1 classes in GoEmotions:** `grief` (support `4`, F1 `0.345`), `relief` (support `10`, F1 `0.378`), `disappointment` (support `127`, F1 `0.452`), `pride` (support `15`, F1 `0.468`), `nervousness` (support `17`, F1 `0.511`).
- **Most confused emotion pairs in Unified Emotions:**
  - *Positive:* `anticipation ↔ trust` (`13.3%` / `12.5%`), `anticipation ↔ optimism` (`11.6%` / `8.7%`), `trust → optimism` (`8.9%`).
  - *Negative:* `shame ↔ guilt` (`14.0%` / `13.0%`), `anger ↔ disgust` (`6.2%` / `5.9%`), `disgust → pessimism` (`6.1%`).

---

## 4. Discussion, Limitations, and Conclusions (Separated from Facts)

### 4.1. Discussion and Interpretation
- **Architecture × corpus interaction:** DeBERTa v3 capitalizes better on longer, cleaner, single-label sequences (*Unified Emotions*), whereas RoBERTa and BERT exhibit stronger robustness on short, noisy, multi-label Reddit texts (*GoEmotions*), particularly under low class support.
- **Seed sensitivity and metric choice:** In `goemotions/negative_emotions`, seed-to-seed standard deviation (`±0.0105–0.0171`) equals or exceeds the gap between architectures; likewise, `Micro-F1` (`0.763` on positive emotions) masks minority-class drops that `Macro-F1` (`0.678`) exposes.

### 4.2. Limitations
1. Very low test support for `grief` (`4`) and `relief` (`10`) in GoEmotions after pure-polarity filtering.
2. Restriction of GoEmotions to pure polarity (`53.8%` of the original corpus), excluding neutral, ambiguous, and mixed-polarity samples.
3. No direct numerical comparability of absolute `Macro-F1` scores between GoEmotions (multi-label, 11–12 classes) and Unified Emotions (multi-class, 6–7 classes).
4. Evaluation focused on intra-task comparisons across architectures (without a paired baseline against prior general models).

### 4.3. Conclusions and Decision on *GoUnid Emo*
1. Binary specialization in *Sentiments* achieves high performance and stability (`0.917–0.930` Macro-F1) across both corpora.
2. Optimal architecture selection depends on corpus formulation and structure: **DeBERTa v3** on *Unified Emotions* (`sentiments`, `negative_emotions`), **RoBERTa** on *GoEmotions* (`positive_emotions`, `negative_emotions`).
3. **Decision on *GoUnid Emo*:** Combining GoEmotions and Unified Emotions into a single training dataset is not recommended due to formulation incompatibility (multi-label vs. multi-class), non-equivalent emotion taxonomies, and domain shift.

---

## 5. Reproducibility Guide

**Verified environment:** Python `3.12.8`, PyTorch `2.6.0+cu124`, `transformers 5.17.0`, `scikit-learn 1.9.1`, GPU `NVIDIA GeForce RTX 4070` (`EntrenamientoGoEmotions/.venv emotions`).

```powershell
$py = ".\EntrenamientoGoEmotions\.venv emotions\Scripts\python.exe"

# 1. Prepare and validate all 6 datasets (Phase 4)
& $py scripts\prepare_datasets.py

# 2. Validation Learning-Rate search (Phase 6, step 1)
foreach ($ds in @("goemotions", "unified_emotions")) {
    foreach ($task in @("sentiments", "positive_emotions", "negative_emotions")) {
        foreach ($arch in @("bert", "roberta", "deberta")) {
            & $py scripts\run_experiment.py --mode lr_search --dataset $ds --task $task --arch $arch
        }
    }
}

# 3. Automatic best-LR selection (Phase 6, step 2)
& $py scripts\select_best_lr.py

# 4. Final 5-seed runs [42..46] (Phase 6, step 3)
$sel = Get-Content "experiments\selected_lrs.json" | ConvertFrom-Json
foreach ($prop in $sel.PSObject.Properties) {
    $c = $prop.Value
    & $py scripts\run_experiment.py --mode final --dataset $c.dataset --task $c.task --arch $c.arch --lr $c.selected_lr
}

# 5. Aggregation, plots, and error analysis (Phase 7)
& $py scripts\analyze_results.py
```
