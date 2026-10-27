# Comparación de BERT, RoBERTa y DeBERTa v3 en GoEmotions

Este repositorio contiene un estudio experimental riguroso para la tarea de **clasificación multietiqueta de emociones** utilizando el dataset **GoEmotions** de Google Research.

El objetivo principal es comparar tres arquitecturas representativas basadas en Transformers (**BERT**, **RoBERTa** y **DeBERTa v3**), analizando dos factores críticos en el rendimiento y la reproducibilidad:
1. **El impacto de la optimización de la tasa de aprendizaje (*Learning Rate*, LR)** de forma individualizada para cada modelo, frente a un valor base fijado.
2. **La variabilidad de los resultados según la semilla aleatoria (*random seed*)**, evaluando la estabilidad estadística a través de múltiples ejecuciones independientes.

---

## 📌 Tabla de Contenidos
- [Dataset](#-dataset)
- [Modelos Evaluados](#-modelos-evaluados)
- [Protocolo Experimental](#-protocolo-experimental)
- [Resultados y Conclusiones Principales](#-resultados-y-conclusiones-principales)
  - [1. Optimización del Learning Rate](#1-optimizaci%C3%B3n-del-learning-rate)
  - [2. Comparativa Final Multi-Seed](#2-comparativa-final-multi-seed-5-semillas)
  - [3. Estudio Extendido: RoBERTa (LR y Épocas)](#3-estudio-extendido-roberta-lr-y-%C3%A9pocas)
  - [4. Conclusiones Clave](#4-conclusiones-clave)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Instalación y Requisitos](#-instalaci%C3%B3n-y-requisitos)
- [Guía de Uso](#-gu%C3%ADa-de-uso)

---

## 📊 Dataset

Se emplea **[GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions)**, un corpus de ~58.000 comentarios de Reddit anotados con 27 categorías de emociones más una categoría neutral (28 clases en total).

- **Naturaleza del problema**: Clasificación multietiqueta (*multi-label classification*), donde un único texto puede expresar cero, una o varias emociones simultáneas.
- **División de datos**: Particiones oficiales de entrenamiento, validación y test.

---

## 🤖 Modelos Evaluados

| Modelo | Identificador HuggingFace | Características destacadas |
| :--- | :--- | :--- |
| **BERT** | `bert-base-uncased` | Modelo de referencia con preentrenamiento MLM y NSP. |
| **RoBERTa** | `roberta-base` | Optimización de BERT sin NSP, mayor volumen de datos y secuencias más largas. |
| **DeBERTa v3** | `microsoft/deberta-v3-base` | Mecanismo de atención desenredada (*disentangled attention*) y entrenamiento adversarial (ELECTRA-style). |

---

## ⚙️ Protocolo Experimental

Para asegurar una comparación justa, se estableció un marco experimental común:

- **Longitud máxima de secuencia (`max_length`)**: 64 tokens.
- **Tamaño de lote (`batch_size`)**: 32.
- **Función de pérdida**: Binary Cross-Entropy con Logits (`BCEWithLogitsLoss`).
- **Épocas base**: 8 épocas con guardado del mejor checkpoint según `val_macro_f1`.
- **Ajuste de Umbrales (*Threshold Tuning*)**: Búsqueda en cuadrícula en validación (37 valores entre 0.05 y 0.95) para optimizar el umbral de decisión por modelo y configuración.
- **Métrica principal de selección**: **Macro F1** (adecuada para penalizar el desbalance de clases en GoEmotions), complementada con Micro F1, Weighted F1, Precision y Recall.

---

## 📈 Resultados y Conclusiones Principales

### 1. Optimización del Learning Rate

Se realizó una exploración en rejilla para cada modelo sobre las tasas $\text{LR} \in \{1\times 10^{-5}, 2\times 10^{-5}, 3\times 10^{-5}, 5\times 10^{-5}\}$:

| Modelo | LR Seleccionado | Val Macro-F1 | Test Macro-F1 | Test Micro-F1 | Observaciones |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **BERT** | **$2\times 10^{-5}$** | $0.5361 \pm 0.0043$ | **$0.5147 \pm 0.0025$** | $0.5851 \pm 0.0017$ | Tasas superiores a $2\times 10^{-5}$ muestran sobreajuste o inestabilidad. |
| **DeBERTa v3** | **$5\times 10^{-5}$** | $0.5424 \pm 0.0033$ | **$0.5206 \pm 0.0042$** | $0.5877 \pm 0.0040$ | Se beneficia de tasas más altas en comparación con BERT. |
| **RoBERTa** | **$5\times 10^{-5}$** | $0.5486 \pm 0.0050$ | **$0.5302 \pm 0.0058$** | $0.5922 \pm 0.0027$ | Consistencia superior en todo el espectro de métricas. |

### 2. Comparativa Final Multi-Seed (5 semillas)

Con el LR óptimo seleccionado, se entrenaron los modelos a lo largo de **5 semillas aleatorias independientes** (`[42, 43, 44, 45, 46]`) para medir la variabilidad estocástica:

| Modelo | LR Óptimo | Macro F1 (Test) | Micro F1 (Test) | Weighted F1 (Test) | Recall Micro (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RoBERTa** | $5\times 10^{-5}$ | **$0.5302 \pm 0.0058$** | **$0.5922 \pm 0.0027$** | **$0.5971 \pm 0.0032$** | $0.6789 \pm 0.0096$ |
| **DeBERTa v3** | $5\times 10^{-5}$ | $0.5206 \pm 0.0042$ | $0.5877 \pm 0.0040$ | $0.5952 \pm 0.0019$ | **$0.6901 \pm 0.0101$** |
| **BERT** | $2\times 10^{-5}$ | $0.5147 \pm 0.0025$ | $0.5851 \pm 0.0017$ | $0.5903 \pm 0.0010$ | $0.6745 \pm 0.0070$ |

*Valores expresados como Media $\pm$ Desviación Típica ($n=5$).*

### 3. Estudio Extendido: RoBERTa (LR y Épocas)

Se profundizó en el comportamiento de RoBERTa explorando tasas mayores ($7\times 10^{-5}$, $1\times 10^{-4}$) y aumentando el horizonte a 12 épocas:
- Incrementar el número de épocas a 12 produjo una reducción en el Macro F1 de test ($0.5148$ vs $0.5302$), señalando una tendencia al sobreajuste hacia las clases mayoritarias.
- Las tasas de aprendizaje más altas ($7\times 10^{-5}$ y $1\times 10^{-4}$) no superaron la configuración base de $5\times 10^{-5}$ con 8 épocas.

### 4. Conclusiones Clave

1. **Jerarquía de Modelos**: **RoBERTa-base** demostró el mejor balance global, superando a BERT en $+1.55$ puntos porcentuales de Macro-F1 y a DeBERTa v3 en $+0.96$ puntos.
2. **Dependencia de la Tasa de Aprendizaje**: Mantener una tasa de aprendizaje idéntica para todos los modelos distorsiona la comparación: mientras que BERT requiere una tasa conservadora ($2\times 10^{-5}$), RoBERTa y DeBERTa alcanzan su máximo potencial a $5\times 10^{-5}$.
3. **Sensibilidad a la Semilla**: Las variaciones de hasta $\pm 0.0058$ en Macro F1 debidas exclusivamente a la semilla inicial justifican la necesidad de reportar medias y desviaciones típicas en tareas multietiqueta desbalanceadas.

---

## 📁 Estructura del Proyecto

```text
├── experiments/
│   ├── lr_study/                     # Experimento principal de búsqueda de LR y variabilidad
│   │   ├── config.json               # Configuración de hiperparámetros y semillas
│   │   └── outputs/                  # Logs (.json), predicciones (.npz), tablas (.csv) y figuras
│   └── roberta_lr_epochs/            # Experimento de exploración extendida de épocas y LR en RoBERTa
│       ├── config.json
│       └── outputs/
├── results/                          # Checkpoints organizados por modelo
│   ├── bert/
│   ├── roberta/
│   └── deberta/
├── GoEmotions_english_v2.ipynb       # Notebook inicial de exploración y prototipado
├── GoEmotions_english_v3_lr_study.ipynb # Pipeline experimental de búsqueda de LR
├── GoEmotions_english_v4_lr_study.ipynb # Pipeline refinado con threshold tuning y multi-seed
├── GoEmotions_english_v5_roberta_lr_epochs.ipynb # Estudio de épocas y LR para RoBERTa
├── test_gpu.ipynb                    # Verificación del soporte CUDA/GPU
├── requirements.txt                  # Dependencias del entorno Python
└── README.md
```

---

## 💻 Instalación y Requisitos

### Requisitos Previos
- Python 3.10+ recomendado.
- GPU con soporte CUDA (NVIDIA) para acelerar el entrenamiento.

### Configuración del Entorno

1. **Clonar el repositorio:**
   ```bash
   git clone <url-del-repositorio>
   cd Emotions
   ```

2. **Crear y activar un entorno virtual:**
   ```bash
   python -m venv .venv
   # En Windows:
   .venv\Scripts\activate
   # En Linux/macOS:
   source .venv/bin/activate
   ```

3. **Instalar PyTorch con aceleración CUDA (ejemplo CUDA 12.4):**
   ```bash
   pip install --upgrade pip
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
   ```

4. **Instalar las dependencias restantes:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Guía de Uso

1. **Verificar el entorno de aceleración:**
   Abre y ejecuta [test_gpu.ipynb](./test_gpu.ipynb) para comprobar la disponibilidad y memoria de la GPU.

2. **Ejecutar el estudio de Learning Rate y Semillas:**
   Abre [GoEmotions_english_v4_lr_study.ipynb](./GoEmotions_english_v4_lr_study.ipynb) para ejecutar la comparación de BERT, RoBERTa y DeBERTa v3, explorar las tasas de aprendizaje y evaluar los modelos con cinco semillas.

3. **Ejecutar el estudio extendido de RoBERTa:**
   Abre [GoEmotions_english_v5_roberta_lr_epochs.ipynb](./GoEmotions_english_v5_roberta_lr_epochs.ipynb) y ejecútalo de principio a fin. El cuaderno compara la configuración de referencia (tasa de aprendizaje `5e-5`, 8 épocas) con tasas de `7e-5` y `1e-4`, y con entrenamientos de hasta 12 épocas. Reutiliza los resultados del estudio anterior para la comparación entre modelos; no vuelve a entrenar BERT ni DeBERTa v3. Los resultados existentes se omiten para permitir reanudar ejecuciones interrumpidas.

   Los artefactos de este estudio se guardan en `experiments/roberta_lr_epochs/outputs/`. En particular, `lr_epochs_summary.csv` resume las configuraciones, `lr_epochs_per_run.csv` contiene resultados por ejecución y `lr_epochs.png` muestra la comparación gráfica. También se guardan métricas, predicciones y registros de entrenamiento por ejecución. La configuración del experimento está en `experiments/roberta_lr_epochs/config.json`.

4. **Consultar los artefactos del estudio de tasas de aprendizaje:**
   Los gráficos y reportes del cuaderno v4 se almacenan en `experiments/lr_study/outputs/`, entre ellos:
   - `experiments/lr_study/outputs/comparative_bar_chart.png`
   - `experiments/lr_study/outputs/radar_*.png`
   - `experiments/lr_study/outputs/comparative_summary.csv`
