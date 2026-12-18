# Material Técnico y Experimental 

## 1. Descripción de los Datasets y Preprocesamiento

El estudio evalúa de forma independiente dos corpus de emociones en inglés con formulaciones complementarias: **GoEmotions** (multietiqueta, desbalanceado, textos cortos de Reddit) y **Unified Emotions** (multiclase excluyente, balanceado, textos multi-fuente).

### 1.1. GoEmotions (polaridad pura y saneamiento de fugas)
- **Fuente:** `google-research-datasets/go_emotions` (configuración `simplified`, 54.263 comentarios originales: `train` 43.410, `validation` 5.426, `test` 5.427).
- **Taxonomía de polaridad (Demszky et al., 2020):**
  - **Positivas (12):** `admiration`, `amusement`, `approval`, `caring`, `desire`, `excitement`, `gratitude`, `joy`, `love`, `optimism`, `pride`, `relief`.
  - **Negativas (11):** `anger`, `annoyance`, `disappointment`, `disapproval`, `disgust`, `embarrassment`, `fear`, `grief`, `nervousness`, `remorse`, `sadness`.
  - **Ambiguas (4) y Neutral (1):** `confusion`, `curiosity`, `realization`, `surprise`, `neutral`.
- **Filtrado de polaridad pura:** Se conservaron exclusivamente muestras cuyas etiquetas pertenecen íntegramente al conjunto positivo (`pure_pos`) o al conjunto negativo (`pure_neg`), excluyendo `only_neu` (16.021), `only_amb_or_amb_neu` (5.190), `pos_plus_amb_or_neu` (1.690), `neg_plus_amb_or_neu` (1.102) y `mixed_pos_neg` (1.023).
- **Control de fugas entre particiones:** Al normalizar texto (`minúsculas + espacios colapsados`), se detectaron y eliminaron `34` textos en `validation` y `33` en `test` presentes en particiones previas, garantizando **0 fugas exactas y 0 normalizadas**.

### 1.2. Unified Emotions (normalización y partición sin fugas)
- **Fuente:** [`unified_emotions_v1.0.0.csv`](file:///c:/Users/bel/Desktop/GIM/Emociones/EntrenamientoUnifiedEmotions/data/unified_emotions_v1.0.0.csv) (65.004 muestras, 13 emociones balanceadas ~5.000/clase).
- **Mapeo de polaridad nativo:**
  - **Positive (6 clases, 30.003):** `anticipation`, `joy`, `love`, `optimism`, `surprise`, `trust`.
  - **Negative (7 clases, 35.001):** `anger`, `disgust`, `fear`, `guilt`, `pessimism`, `sadness`, `shame`.
- **Normalización (`normalize_text_ue`):** Eliminación de marcas de origen (`á`, `:emoji_name:`), unificación de comillas y corrección de espaciado tokenizado para impedir atajos superficiales. Se descartaron `2` textos vacíos en `train` y `35` (`validation`) + `28` (`test`) colisiones post-normalización, manteniendo **0 fugas entre splits**.

### 1.3. Resumen cuantitativo de los 6 conjuntos finales

| Dataset | Tarea | Formulación | Clases | Train | Validation | Test | Total | Fugas |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **GoEmotions** | `sentiments` | Binaria (`single_label`) | 2 | 23.349 | 2.921 | 2.900 | **29.170** | 0 |
| **GoEmotions** | `positive_emotions` | Multietiqueta (`multi_label`) | 12 | 15.216 | 1.911 | 1.833 | **18.960** | 0 |
| **GoEmotions** | `negative_emotions` | Multietiqueta (`multi_label`) | 11 | 8.133 | 1.010 | 1.067 | **10.210** | 0 |
| **Unified Emotions** | `sentiments` | Binaria (`single_label`) | 2 | 52.000 | 6.466 | 6.473 | **64.939** | 0 |
| **Unified Emotions** | `positive_emotions` | Multiclase (`single_label`) | 6 | 24.000 | 2.992 | 2.986 | **29.978** | 0 |
| **Unified Emotions** | `negative_emotions` | Multiclase (`single_label`) | 7 | 28.000 | 3.474 | 3.487 | **34.961** | 0 |

---

## 2. Metodología Experimental, Arquitecturas y Configuraciones

### 2.1. Arquitecturas evaluadas
1. **BERT:** `bert-base-uncased`
2. **RoBERTa:** `roberta-base`
3. **DeBERTa v3:** `microsoft/deberta-v3-base`

### 2.2. Protocolo común de entrenamiento
- **Carga y precisión:** Pesos en `FP32`, entrenamiento con precisión mixta AMP (`fp16=True`) y `TF32` habilitado en GPU (`NVIDIA GeForce RTX 4070`).
- **Longitud máxima (`max_length`):** `64` tokens en GoEmotions; `128` tokens en Unified Emotions. Padding dinámico por lote a múltiplo de `8`.
- **Optimizador y planificación:** AdamW, `batch_size = 32`, máximo `8` épocas, `lr_scheduler_type = "cosine"`, `warmup_steps = 300`, `weight_decay = 0.01`, `EarlyStoppingCallback(patience=2)` sobre `val_macro_f1`.
- **Restauración del mejor checkpoint:** `restore_best_checkpoint()` vía `from_pretrained` + `load_state_dict(..., strict=True)` para evitar la omisión de pesos `LayerNorm` en `transformers 5.17.0`.
- **Funciones de pérdida y decisión:**
  - *Sentiments* (Unified Emotions): `CrossEntropyLoss` estándar + `argmax`.
  - *Sentiments* (GoEmotions, desbalanceo `1,87:1`): `CrossEntropyLoss` con pesos inversos balanceados por clase + `argmax`.
  - *Positive/Negative Emotions* (Unified Emotions): `CrossEntropyLoss` estándar + `argmax`.
  - *Positive/Negative Emotions* (GoEmotions): `BCEWithLogitsLoss` con `pos_weight = min(N_neg / N_pos, 50.0)` y optimización de umbrales por clase en validación sobre rejilla de 37 valores `[0.05, 0.95]` (paso `0.025`).

### 2.3. Optimización de *Learning Rate* y Semillas
- **Rejillas exploradas (semillas `[42, 43]`, criterio `val_macro_f1`):**
  - GoEmotions: `[1e-5, 2e-5, 3e-5, 5e-5]`
  - Unified Emotions: `[2e-5, 3e-5, 5e-5, 7e-5]`
- **Semillas finales:** `[42, 43, 44, 45, 46]` (5 semillas por combinación = **90 entrenamientos finales**).
- **Tasas de aprendizaje seleccionadas (`selected_lrs.json`):**

| Dataset | Tarea | BERT | RoBERTa | DeBERTa v3 |
|---|---|---:|---:|---:|
| **GoEmotions** | `sentiments` | `1e-5` | `1e-5` | `2e-5` |
| **GoEmotions** | `positive_emotions` | `2e-5` | `1e-5` | `5e-5` |
| **GoEmotions** | `negative_emotions` | `1e-5` | `1e-5` | `3e-5` |
| **Unified Emotions** | `sentiments` | `5e-5` | `3e-5` | `5e-5` |
| **Unified Emotions** | `positive_emotions` | `7e-5` | `7e-5` | `7e-5` |
| **Unified Emotions** | `negative_emotions` | `5e-5` | `5e-5` | `5e-5` |

---

## 3. Resultados Experimentales (Hechos Observados)

> Tablas fuente completas en [`results/analysis/tables/`](file:///c:/Users/bel/Desktop/GIM/Emociones/results/analysis/tables/summary_mean_std.csv) y figuras en [`results/analysis/figures/`](file:///c:/Users/bel/Desktop/GIM/Emociones/results/analysis/figures/comparative_macro_f1.png).

### 3.1. Tabla comparativa principal (Test, Media ± DE, $n=5$)

| Dataset | Tarea | Arquitectura | Test Macro-F1 | Test Weighted-F1 | Test Acc / Micro-F1 |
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

### 3.2. Resultados por clase y análisis de errores
- **Acuerdo entre arquitecturas:** `94,3–95,0 %` en *Sentiments* (ambos corpus), `86,2–88,2 %` en *Unified Emotions* (`positive`/`negative`), `74,7–78,2 %` en `goemotions/positive_emotions` y `50,8–57,7 %` en `goemotions/negative_emotions`.
- **Clases con menor F1 en GoEmotions:** `grief` (soporte `4`, F1 `0.345`), `relief` (soporte `10`, F1 `0.378`), `disappointment` (soporte `127`, F1 `0.452`), `pride` (soporte `15`, F1 `0.468`), `nervousness` (soporte `17`, F1 `0.511`).
- **Pares más confundidos en Unified Emotions:**
  - *Positive:* `anticipation ↔ trust` (`13,3 %` / `12,5 %`), `anticipation ↔ optimism` (`11,6 %` / `8,7 %`), `trust → optimism` (`8,9 %`).
  - *Negative:* `shame ↔ guilt` (`14,0 %` / `13,0 %`), `anger ↔ disgust` (`6,2 %` / `5,9 %`), `disgust → pessimism` (`6,1 %`).

---

## 4. Discusión, Limitaciones y Conclusiones (Separadas de los Hechos)

### 4.1. Discusión e Interpretación
- **Dependencia arquitectura × corpus:** DeBERTa v3 aprovecha mejor secuencias más largas, limpias y de etiqueta única (*Unified Emotions*), mientras que RoBERTa y BERT muestran mayor estabilidad en textos cortos, ruidosos y multietiqueta (*GoEmotions*), especialmente cuando el soporte por clase es reducido.
- **Sensibilidad a semillas y métricas:** En `goemotions/negative_emotions`, la desviación entre semillas (`±0.0105–0.0171`) iguala o supera la diferencia entre arquitecturas; asimismo, `Micro-F1` (`0.763` en positivas) enmascara el bajo rendimiento de clases raras que `Macro-F1` (`0.678`) revela.

### 4.2. Limitaciones
1. Soporte muy bajo en test para `grief` (`4`) y `relief` (`10`) en GoEmotions tras el filtrado de polaridad pura.
2. Acotación de GoEmotions a polaridad pura (`53,8 %` del corpus original), excluyendo neutras, ambiguas y mixtas.
3. No comparabilidad numérica directa de `Macro-F1` entre GoEmotions (multietiqueta, 11–12 clases) y Unified Emotions (multiclase, 6–7 clases).
4. Evaluación centrada en comparaciones intra-tarea entre arquitecturas (sin línea base pareada de modelos generales previos).

### 4.3. Conclusiones y Decisión sobre *GoUnid Emo*
1. La especialización binaria en *Sentiments* ofrece alto rendimiento y estabilidad (`0.917–0.930` Macro-F1) en ambos corpus.
2. La elección de arquitectura óptima depende de la formulación y estructura del corpus: **DeBERTa v3** en *Unified Emotions* (`sentiments`, `negative_emotions`), **RoBERTa** en *GoEmotions* (`positive_emotions`, `negative_emotions`).
3. **Decisión sobre *GoUnid Emo*:** Se descarta combinar GoEmotions y Unified Emotions en un único entrenamiento por incompatibilidad de formulación (multietiqueta vs. multiclase), taxonomías no equivalentes y desplazamiento de dominio.

---

## 5. Guía de Reproducibilidad

**Entorno verificado:** Python `3.12.8`, PyTorch `2.6.0+cu124`, `transformers 5.17.0`, `scikit-learn 1.9.1`, GPU `NVIDIA GeForce RTX 4070` (`EntrenamientoGoEmotions/.venv emotions`).

```powershell
$py = ".\EntrenamientoGoEmotions\.venv emotions\Scripts\python.exe"

# 1. Preparación y validación de los 6 datasets (Fase 4)
& $py scripts\prepare_datasets.py

# 2. Búsqueda de Learning Rate en validación (Fase 6, paso 1)
foreach ($ds in @("goemotions", "unified_emotions")) {
    foreach ($task in @("sentiments", "positive_emotions", "negative_emotions")) {
        foreach ($arch in @("bert", "roberta", "deberta")) {
            & $py scripts\run_experiment.py --mode lr_search --dataset $ds --task $task --arch $arch
        }
    }
}

# 3. Selección automática de mejor LR (Fase 6, paso 2)
& $py scripts\select_best_lr.py

# 4. Ejecuciones finales sobre 5 semillas [42..46] (Fase 6, paso 3)
$sel = Get-Content "experiments\selected_lrs.json" | ConvertFrom-Json
foreach ($prop in $sel.PSObject.Properties) {
    $c = $prop.Value
    & $py scripts\run_experiment.py --mode final --dataset $c.dataset --task $c.task --arch $c.arch --lr $c.selected_lr
}

# 5. Agregación, gráficos y análisis de errores (Fase 7)
& $py scripts\analyze_results.py
```
