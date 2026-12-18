# Arquitectura del Proyecto y Metodología Experimental

## 1. Separación entre Entrenamientos Históricos y Experimentos Controlados

| Aspecto | Entrenamientos Históricos | Nuevos Experimentos Controlados |
|---|---|---|
| **Ubicación** | `EntrenamientoGoEmotions/` y `EntrenamientoUnifiedEmotions/` | `src/`, `scripts/`, `data/prepared/`, `experiments/`, `results/` |
| **Datasets** | Completos originales (GoEmotions 28 clases; Unified Emotions 13 clases) | Subconjuntos preparados por polaridad (`sentiments`, `positive_emotions`, `negative_emotions`) con 0 fugas entre particiones |
| **Implementación** | Notebooks independientes | Módulos Python centralizados (`src/`) + CLI (`scripts/`) |
| **Resultados** | `Entrenamiento*/experiments/` y `Entrenamiento*/outputs/` | `experiments/` y `results/analysis/` |

**Regla de integridad:** Los nuevos experimentos nunca leen ni sobrescriben checkpoints, predicciones ni datasets particionados de las carpetas históricas (únicamente `scripts/prepare_datasets.py` lee el CSV fuente original `EntrenamientoUnifiedEmotions/data/unified_emotions_v1.0.0.csv` en modo solo lectura).

---

## 2. Dónde Consultar Resultados y Modelos

- **Métricas agregadas (media ± DE sobre 5 semillas), comparaciones pareadas y matrices de confusión:** `results/analysis/tables/` y `results/analysis/figures/`.
- **Predicciones por ejecución (`.npz`), configuraciones (`_config.json`), historiales (`_log_history.json`) y `selected_lrs.json`:** `experiments/<dataset>/<task>/outputs/`.
- **Resultados históricos completos:** `EntrenamientoGoEmotions/experiments/` y `EntrenamientoUnifiedEmotions/experiments/`.

---

## 3. Cómo Incorporar Nuevos Experimentos a la Infraestructura

1. **Añadir un nuevo dataset o tarea:**
   - Generar sus particiones `train.parquet`, `validation.parquet`, `test.parquet` y `metadata.json` (`problem_type`, `classes`, `label2id`, `id2label`) bajo `data/prepared/<nuevo_dataset>/<nueva_tarea>/`.
   - Registrar el nombre del dataset/tarea y sus valores por defecto (`max_length`, `lr_grid`) en `src/config.py` (`VALID_DATASETS`, `VALID_TASKS`, `DATASET_DEFAULTS`).
2. **Añadir una nueva arquitectura Transformer:**
   - Añadir su clave e identificador de HuggingFace en `MODEL_SPECS` dentro de `src/config.py`.
3. **Ejecutar y validar:**
   - Probar primero con `--smoke-test` en un `--output-root` temporal.
   - Ejecutar `python -m unittest discover -s tests -v` antes de lanzar entrenamientos completos.
