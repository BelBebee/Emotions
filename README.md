# Clasificación de Emociones y Sentimientos con Transformers

Repositorio principal de investigación sobre clasificación de emociones y sentimientos con **BERT** (`bert-base-uncased`), **RoBERTa** (`roberta-base`) y **DeBERTa v3** (`microsoft/deberta-v3-base`).

---

## Diferencia Metodológica Fundamental

Este proyecto distingue de forma estricta **dos etapas metodológicas independientes** que **no deben mezclarse**:

1. **Entrenamientos históricos sobre datasets completos (`EntrenamientoGoEmotions/` y `EntrenamientoUnifiedEmotions/`):**
   - Utilizan los datasets completos originales (`GoEmotions` de 28 clases multietiqueta y `Unified Emotions` de 13 clases multiclase).
   - Se conservan íntegros como antecedentes experimentales en notebooks independientes.
2. **Nuevos experimentos controlados (`src/`, `scripts/`, `data/prepared/`, `experiments/`, `results/`):**
   - Utilizan los **6 datasets preparados y saneados** (polaridad pura y 0 fugas entre `train`/`validation`/`test`) para comparar de forma controlada **3 tareas** (*Sentiments*, *Positive Emotions*, *Negative Emotions*) × **3 arquitecturas** × **2 datasets** (18 combinaciones × 5 semillas = 90 entrenamientos finales).

---

## Estructura del Repositorio

| Directorio / Archivo | Propósito |
|---|---|
| `EntrenamientoGoEmotions/` | Proyecto histórico sobre GoEmotions completo (28 clases). |
| `EntrenamientoUnifiedEmotions/` | Proyecto histórico sobre Unified Emotions completo (13 clases) y CSV fuente `data/unified_emotions_v1.0.0.csv`. |
| `data/prepared/` | Los 6 datasets preparados (`goemotions/`, `unified_emotions/` × 3 tareas) y `preparation_report.json`. |
| `src/` | Infraestructura modular compartida (`config.py`, `data_loader.py`, `modeling.py`, `evaluation.py`, `tracking.py`, `trainer.py`). |
| `scripts/` | Orquestadores CLI (`prepare_datasets.py`, `run_experiment.py`, `select_best_lr.py`, `analyze_results.py`). |
| `experiments/` | Configuraciones, predicciones (`.npz`), historiales (`.json`), métricas por clase y `selected_lrs.json` de los nuevos experimentos controlados. |
| `results/analysis/` | Tablas agregadas (`tables/`) y gráficos (`figures/`) generados a partir de las 90 ejecuciones finales. |
| `docs/` | Documentación metodológica (`METODOLOGIA_Y_ARQUITECTURA.md`) y materiales para el artículo científico (`docs/paper/`). |
| `tests/` | Suite de pruebas automatizadas (`test_infrastructure.py`). |

---

## Guía Rápida de Ejecución

### Entorno Python
Usa el entorno virtual CUDA existente (por ejemplo, `.\EntrenamientoUnifiedEmotions\.venv emotions\Scripts\python.exe` o `.\EntrenamientoGoEmotions\.venv emotions\Scripts\python.exe`).

### Nuevos experimentos controlados
```powershell
$py = ".\EntrenamientoUnifiedEmotions\.venv emotions\Scripts\python.exe"

# 1. Preparar y validar los 6 datasets en data/prepared/
& $py scripts\prepare_datasets.py

# 2. Ejecutar tests y smoke test controlado
& $py -m unittest discover -s tests -v

# 3. Ejecutar un experimento individual (ejemplo)
& $py scripts\run_experiment.py --mode single --dataset goemotions --task sentiments --arch bert --lr 1e-5 --seed 42

# 4. Regenerar tablas y gráficos comparativos en results/analysis/
& $py scripts\analyze_results.py
```

### Entrenamientos históricos
Abrir y ejecutar los notebooks originales dentro de `EntrenamientoGoEmotions/` (`GoEmotions_english_v4_lr_study.ipynb`) o `EntrenamientoUnifiedEmotions/` (`Unified_emotions_english_v4_lr_study_128_5seeds.ipynb`).

---

## Documentación Adicional
- Arquitectura detallada y extensión a nuevos experimentos: [`docs/METODOLOGIA_Y_ARQUITECTURA.md`](docs/METODOLOGIA_Y_ARQUITECTURA.md)
- Material para el artículo (nuevos experimentos): [`docs/paper/paper_material.md`](docs/paper/paper_material.md) / [`docs/paper/paper_material_en.md`](docs/paper/paper_material_en.md)
- Material para el artículo (históricos): [`docs/paper/exp1_paper_material.md`](docs/paper/exp1_paper_material.md), [`docs/paper/exp2_paper_material.md`](docs/paper/exp2_paper_material.md)
