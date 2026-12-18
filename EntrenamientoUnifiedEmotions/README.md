# Clasificación de emociones en texto

Proyecto experimental para preparar el conjunto **Unified Emotions** y comparar modelos Transformer en una tarea de clasificación multiclase de una sola etiqueta. Los experimentos estudian BERT, RoBERTa y DeBERTa v3, la longitud de entrada, la tasa de aprendizaje, la variabilidad entre semillas y el efecto de normalizar ciertas marcas del texto.

## Contenido

| Ruta | Contenido |
|---|---|
| `data/` | CSV original y particiones `train`, `validation` y `test`. |
| `data_preparation.ipynb` | Inspección, comprobaciones, análisis de duplicados y partición estratificada 80/10/10. |
| `Unified_emotions_english_v2.ipynb` | Comparación inicial de BERT, RoBERTa y DeBERTa v3 con longitud máxima de 128 tokens. |
| `Unified_emotions_english_v2_len256.ipynb` | Experimento comparable con longitud máxima de 256 tokens. |
| `Unified_emotions_english_v4_lr_study*.ipynb` | Estudios de tasa de aprendizaje, semillas y longitud; hay ejecuciones de texto original y normalizado. |
| `Comparison_original_vs_normalised.ipynb` | Comparación pareada de predicciones guardadas entre texto original y normalizado. No entrena modelos. |
| `Seeds_and_hyperparameters_bert.ipynb` | Estudio específico de variabilidad entre semillas e hiperparámetros de BERT. |
| `Marker_ablation.ipynb` | Evalúa cómo afectan al rendimiento la eliminación o inyección de marcas del texto. |
| `Ensemble_and_error_analysis.ipynb` | Ensambles, pares de emociones confundidos y auditoría de textos similares. |
| `experiments/` | Configuraciones y resultados detallados de los estudios (predicciones, historiales y resúmenes). |
| `models/`, `results/` | Modelos/tokenizadores y checkpoints de entrenamiento guardados. |
| `outputs/` | Métricas, matrices de confusión, gráficos y artefactos de análisis. |
| `requirements.txt` | Dependencias Python usadas en el proyecto. |

## Datos

El CSV fuente esperado es `data/unified_emotions_v1.0.0.csv`. El notebook de preparación genera `data/train.csv`, `data/validation.csv` y `data/test.csv`, manteniendo una partición estratificada y agrupada para controlar la distribución de clases y evitar que textos duplicados relacionados se repartan entre conjuntos. Las columnas principales que usan los experimentos son `text` y `emotion`; también puede haber columnas auxiliares como `sentiment` y `cluster`.

La tarea contiene 13 clases emocionales, con una etiqueta por texto. El notebook de preparación verifica el CSV y las particiones antes de guardarlas. Si los CSV particionados ya están disponibles, se puede comenzar directamente por los experimentos sin volver a regenerarlos.

## Entorno e instalación

Se recomienda Python 3.10 o posterior y Jupyter. Desde la raíz del proyecto, en Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Los cuadernos de entrenamiento usan PyTorch y Transformers. Para entrenar con GPU NVIDIA, instala la versión de PyTorch compatible con la versión de CUDA disponible en el equipo, siguiendo las instrucciones oficiales de PyTorch. Sin GPU, el entrenamiento puede ser considerablemente más lento. Para registrar el entorno en Jupyter:

```powershell
python -m ipykernel install --user --name emociones --display-name "Python (emociones)"
jupyter notebook
```

`requirements.txt` incluye paquetes para otros usos (por ejemplo, audio e imagen); no todos son necesarios para ejecutar los cuadernos de clasificación de texto.

## Flujo recomendado

1. Coloca el dataset fuente en `data/unified_emotions_v1.0.0.csv`.
2. Ejecuta `data_preparation.ipynb` para inspeccionar y producir las particiones.
3. Ejecuta el notebook de comparación inicial a 128 tokens y, si corresponde, el de 256 tokens.
4. Usa `Unified_emotions_english_v4_lr_study.ipynb` o sus variantes para estudiar tasas de aprendizaje, semillas y texto normalizado. Estos experimentos guardan artefactos bajo `experiments/` y `results/`.
5. Ejecuta los notebooks de análisis (`Comparison_original_vs_normalised.ipynb`, `Marker_ablation.ipynb` y `Ensemble_and_error_analysis.ipynb`) después de disponer de las predicciones/modelos que requieren.

Los cuadernos guardan resultados y gráficos en disco. Si se vuelven a ejecutar experimentos con configuraciones distintas, revisa las rutas de salida y la configuración al inicio del cuaderno para evitar mezclar ejecuciones. Algunos análisis verifican que las etiquetas guardadas coincidan con `data/test.csv` y detienen la ejecución si detectan particiones incompatibles.

## Evaluación e interpretación

Las métricas principales son accuracy y macro-F1, complementadas con métricas por clase, matrices de confusión y comparaciones entre semillas. Macro-F1 asigna el mismo peso a cada emoción. En los estudios repetidos, los resultados se resumen como media y desviación estándar entre semillas y, en algunos casos, con intervalos bootstrap sobre el conjunto de prueba.

Las comparaciones entre configuraciones deben ser pareadas cuando comparten semillas. Una diferencia pequeña frente a la variabilidad entre semillas no constituye por sí sola evidencia de una mejora fiable. Los resultados de ensambles requieren varios modelos durante la inferencia y no deben interpretarse como el rendimiento de un único modelo.

## Reproducibilidad

- La preparación fija una semilla para repetir la partición de datos.
- Los experimentos registran semillas, predicciones y/o historiales para permitir comparaciones posteriores.
- Conserva juntos los CSV de datos y los artefactos de la ejecución: algunos notebooks los necesitan para reconstruir las métricas.
- Los modelos preentrenados pueden descargarse desde Hugging Face al ejecutar los notebooks; se requiere acceso a internet en el entorno de ejecución.

## Nota sobre el alcance

Este repositorio contiene notebooks experimentales y resultados guardados, no una API o aplicación de inferencia lista para producción. Las conclusiones corresponden a las particiones, configuraciones y ejecuciones descritas en cada notebook.
