# Material Técnico y Experimental para el Artículo Científico — Experimento 1 (GoEmotions, 28 clases)

> **Propósito:** Documento técnico organizado sobre [`EntrenamientoGoEmotions`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions) (clasificación multietiqueta general de emociones en **GoEmotions**), manteniendo separación estricta entre **hechos observados**, **interpretación** y **conclusiones**.

---

## 1. Descripción del Dataset y Preprocesamiento

- **Fuente:** `google-research-datasets/go_emotions` (configuración `simplified`), 54.263 comentarios en inglés de Reddit anotados con **28 categorías** (27 emociones + `neutral`).
- **Naturaleza del problema:** Clasificación **multietiqueta** (*multi-label*), donde cada texto puede tener una o varias etiquetas simultáneas (promedio ~`1,18` etiquetas/texto en entrenamiento).
- **Particiones oficiales utilizadas:**
  - `train`: **43.410** textos
  - `validation`: **5.426** textos
  - `test`: **5.427** textos
- **Desbalanceo:** Fuerte desequilibrio de clases (~`185:1` entre `neutral` con `14.219` ocurrencias en `train` y `grief` con `77`). Nueve clases minoritarias (`desire`, `disgust`, `embarrassment`, `fear`, `grief`, `nervousness`, `pride`, `relief`, `remorse`) alcanzan el tope de ponderación `pos_weight = 50`.

---

## 2. Metodología Experimental, Arquitecturas y Configuraciones

- **Arquitecturas evaluadas:** `bert-base-uncased` (BERT), `roberta-base` (RoBERTa) y `microsoft/deberta-v3-base` (DeBERTa v3).
- **Protocolo común (`GoEmotions_english_v4_lr_study.ipynb`):**
  - `max_length = 64`, `batch_size = 32` (padding dinámico a múltiplo de `8`).
  - Carga en `FP32`, entrenamiento AMP (`fp16=True`) con `TF32` en GPU (`NVIDIA GeForce RTX 4070`).
  - Máximo `8` épocas, `EarlyStoppingCallback(patience=2)` monitorizando `val_macro_f1`, scheduler `cosine`, `warmup_steps = 300`, `weight_decay = 0.01`.
  - Restauración explícita del mejor checkpoint mediante `restore_best_checkpoint()`.
  - **Función de pérdida:** `BCEWithLogitsLoss` con `pos_weight = min(N_neg / N_pos, 50.0)`.
  - **Ajuste de umbrales:** Búsqueda por clase en validación sobre 37 valores en `[0.05, 0.95]` (paso `0.025`) maximizando F1 por clase.
- **Búsqueda de *Learning Rate*:** Rejilla común `[1e-5, 2e-5, 3e-5, 5e-5]` sobre semillas `[42, 43]`, con regla de parsimonia frente al baseline `2e-5`. Valores seleccionados: **BERT `2e-5`**, **RoBERTa `5e-5`**, **DeBERTa v3 `5e-5`**.
- **Estudio extendido de RoBERTa (`GoEmotions_english_v5_roberta_lr_epochs.ipynb`):** Evaluó tasas mayores (`7e-5`, `1e-4`) y `12` épocas (`n=3`).

---

## 3. Resultados Experimentales (Hechos Observados)

> Tablas fuente en [`lr_study_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/lr_study/outputs/lr_study_summary.csv), [`comparative_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/lr_study/outputs/comparative_summary.csv) y [`lr_epochs_summary.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/roberta_lr_epochs/outputs/lr_epochs_summary.csv).

### 3.1. Comparativa final multi-semilla (`n = 5`, semillas `42..46`)

| Modelo | LR | Val Macro-F1 | Test Macro-F1 | Test Micro-F1 | Test Weighted-F1 | Test Samples-F1 | Test Macro P / R |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BERT** | `2e-5` | `0.5361 ± 0.0043` | `0.5147 ± 0.0025` | `0.5851 ± 0.0017` | `0.5903 ± 0.0010` | `0.6070 ± 0.0029` | `0.4848 / 0.5802` |
| **DeBERTa v3** | `5e-5` | `0.5424 ± 0.0033` | `0.5206 ± 0.0042` | `0.5877 ± 0.0040` | `0.5952 ± 0.0019` | `0.6106 ± 0.0034` | `0.4716 / 0.6009` |
| **RoBERTa** | `5e-5` | **`0.5486 ± 0.0050`** | **`0.5302 ± 0.0058`** | **`0.5922 ± 0.0027`** | **`0.5971 ± 0.0032`** | **`0.6139 ± 0.0031`** | `0.4905 / 0.6007` |

### 3.2. Exploración de *Learning Rate* y estudio extendido en RoBERTa
- En la búsqueda de LR (`lr_study_summary.csv`): BERT alcanzó su mejor compromiso en `2e-5` (`0.5147 ± 0.0025` en test); DeBERTa v3 alcanzó `0.5243 ± 0.0082` en `3e-5` y `0.5206 ± 0.0042` en `5e-5` (seleccionado por validación `0.5424`); RoBERTa mejoró progresivamente hasta `5e-5` (`0.5302 ± 0.0058`).
- En `roberta_lr_epochs` (`n=3` semillas): aumentar a `12` épocas redujo el Test Macro-F1 en todos los LRs (`0.5148 ± 0.0103` con `5e-5`, `0.5161 ± 0.0036` con `7e-5`, `0.5166 ± 0.0037` con `1e-4`), y tasas `7e-5` / `1e-4` a `8` épocas (`0.5233` / `0.5226`) no superaron la referencia `5e-5` a `8` épocas (`0.5302`).

---

## 4. Discusión, Limitaciones y Conclusiones

- **Jerarquía de modelos:** **RoBERTa** obtuvo el mejor rendimiento global en GoEmotions (28 clases), superando a BERT en `+0.0155` y a DeBERTa v3 en `+0.0096` de Test Macro-F1.
- **Importancia del LR por arquitectura:** Fijar un LR único (`2e-5`) penaliza a RoBERTa (`0.5241`) y DeBERTa v3 (`0.5200`), mientras que `5e-5` desbloquea su mejor desempeño.
- **Limitaciones:** Fuerte desbalanceo (`185:1`), uso de particiones oficiales sin limpieza de solapamientos inter-split (~94 textos detectados posteriormente en la Fase 3) y sensibilidad a la semilla (`±0.0058` en RoBERTa).

---

## 5. Reproducibilidad

- **Cuadernos principales:** [`GoEmotions_english_v4_lr_study.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/GoEmotions_english_v4_lr_study.ipynb) y [`GoEmotions_english_v5_roberta_lr_epochs.ipynb`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/GoEmotions_english_v5_roberta_lr_epochs.ipynb).
- **Configuraciones y artefactos:** [`experiments/lr_study/config.json`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/lr_study/config.json) y [`experiments/roberta_lr_epochs/config.json`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoGoEmotions/experiments/roberta_lr_epochs/config.json).
