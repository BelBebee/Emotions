# Material Técnico y Experimental para el Artículo Científico — Experimento 2 (Unified Emotions, 13 clases)

> **Propósito:** Documento técnico organizado sobre [`EntrenamientoUnifiedEmotions`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions) (clasificación multiclase general de emociones en **Unified Emotions**), manteniendo separación estricta entre **hechos observados**, **interpretación** y **conclusiones**.

---

## 1. Descripción del Dataset y Preprocesamiento

- **Fuente:** [`unified_emotions_v1.0.0.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/data/unified_emotions_v1.0.0.csv), **65.004** textos en inglés anotados con **13 clases emocionales excluyentes** (~5.000 muestras por clase: `anger`, `anticipation`, `disgust`, `fear`, `guilt`, `joy`, `love`, `optimism`, `pessimism`, `sadness`, `shame`, `surprise`, `trust`).
- **Partición sin fugas (`data_preparation.ipynb`):** `StratifiedGroupKFold(n_splits=10)` agrupado por texto normalizado `_key`: `train` (**52.002**, 80 %), `validation` (**6.501**, 10 %) y `test` (**6.501**, 10 %), con **0 fugas** entre particiones.
- **Texto original vs. normalizado:** Se ejecutó el estudio principal sobre texto original (`lr_study_unified`) y una réplica con `normalize_text` (`lr_study_unified_norm`) que elimina marcadores de origen (`á`, `:emoji_name:`, espaciado tokenizado) para evitar atajos superficiales.

---

## 2. Metodología Experimental, Arquitecturas y Configuraciones

- **Arquitecturas evaluadas:** `bert-base-uncased` (BERT), `roberta-base` (RoBERTa) y `microsoft/deberta-v3-base` (DeBERTa v3).
- **Protocolo común (`Unified_emotions_english_v4_lr_study_128_5seeds.ipynb`):**
  - `max_length = 128` (y comparativas previas a `256` tokens con `GRAD_ACCUM = {("deberta", 256): 2}`), `batch_size = 32`.
  - `CrossEntropyLoss` sin pesos (clases balanceadas), `argmax`, `8` épocas máx., `EarlyStoppingCallback(patience=2)` sobre `val_macro_f1`, `cosine` scheduler, `warmup_steps = 300`, `weight_decay = 0.01`, AMP `fp16=True` + `restore_best_checkpoint()`.
- **Búsqueda de *Learning Rate* (`n=2` búsqueda, `n=5` semillas `42..46` finales):**
  - Rejilla explorada: `[2e-5, 3e-5, 5e-5, 7e-5, 1e-4]`.
  - Valores seleccionados en `lr_study_unified`: **BERT `1e-4`**, **RoBERTa `7e-5`**, **DeBERTa v3 `1e-4`**.

---

## 3. Resultados Experimentales (Hechos Observados)

> Tablas fuente en [`comparative_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/experiments/lr_study_unified/outputs/comparative_summary.csv), [`lr_study_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/experiments/lr_study_unified/outputs/lr_study_summary.csv), [`lr_study_unified_norm/outputs/comparative_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/experiments/lr_study_unified_norm/outputs/comparative_summary.csv) y [`ensembles.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/experiments/lr_study_unified/outputs/ensembles.csv).

### 3.1. Comparativa final multi-semilla (`128` tokens, `n = 5`, texto original vs. normalizado)

| Modelo | LR (orig.) | Test Macro-F1 (Original) | Test Accuracy (Original) | Test Macro-F1 (Normalizado) | Acc >100 palabras (Orig.) |
|---|---:|---:|---:|---:|---:|
| **BERT** | `1e-4` | `0.7957 ± 0.0046` | `0.7963 ± 0.0047` | `0.7942 ± 0.0024` | `0.6431 ± 0.0092` |
| **RoBERTa** | `7e-5` | `0.7920 ± 0.0025` | `0.7929 ± 0.0022` | `0.7838 ± 0.0050` | `0.6243 ± 0.0170` |
| **DeBERTa v3** | `1e-4` | **`0.8014 ± 0.0014`** | **`0.8018 ± 0.0018`** | **`0.7964 ± 0.0022`** | `0.6387 ± 0.0272` |

### 3.2. Efecto de *Learning Rate*, longitud y ensambles
- **Impacto del LR:** Pasar de `2e-5` a `5e-5`/`1e-4` mejoró el Test Macro-F1 en `5/5` semillas en las tres arquitecturas: BERT (`0.7794 → 0.7957`), RoBERTa (`0.7805 → 0.7920`) y DeBERTa v3 (`0.7803 → 0.8014`).
- **Efecto de normalización (`global_comparison.csv`):** Eliminar marcadores de origen redujo el rendimiento de RoBERTa (`-0.0082`, IC 95 % `[-0.0121, -0.0041]`) y DeBERTa v3 (`-0.0050`, IC 95 % `[-0.0090, -0.0014]`) con sus LRs finales, demostrando que explotaban atajos de formato más que BERT (`-0.0014`).
- **Ensambles (`ensembles.csv`, texto original):** Promediar las 5 semillas eleva el Macro-F1 a `0.8102` (BERT), `0.8123` (RoBERTa) y `0.8215` (DeBERTa v3); combinar las 3 arquitecturas alcanza `0.8187 ± 0.0031`, y los 15 modelos juntos alcanzan **`0.8283`**.

---

## 4. Discusión, Limitaciones y Conclusiones

- **Jerarquía de modelos:** **DeBERTa v3** es la arquitectura más sólida en Unified Emotions (13 clases) tanto en texto original (`0.8014 ± 0.0014`) como normalizado (`0.7964 ± 0.0022`).
- **Importancia de la normalización:** Sin normalizar marcadores superficiales (`á`, emojis, espaciado), RoBERTa y DeBERTa v3 obtienen ganancias espurias.
- **Limitaciones:** Textos largos (>100 palabras, truncados a `128` tokens) muestran menor precisión (`~62–64 %`) y duplicados con etiquetas contradictorias dentro del mismo split fijan un techo de rendimiento.

---

## 5. Reproducibilidad

- **Cuadernos principales:** [`data_preparation.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/data_preparation.ipynb), [`Unified_emotions_english_v4_lr_study_128_5seeds.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/Unified_emotions_english_v4_lr_study_128_5seeds.ipynb), [`Unified_emotions_english_v4_lr_study_128_5seeds_normalized.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/Unified_emotions_english_v4_lr_study_128_5seeds_normalized.ipynb) y [`Comparison_original_vs_normalised.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/Comparison_original_vs_normalised.ipynb).
