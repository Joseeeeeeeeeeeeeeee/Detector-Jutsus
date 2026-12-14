# Detector de sellos de Naruto

Proyecto final de Procesamiento Digital de Imágenes.

Universidad de Concepción - Facultad de Ingeniería.
Departamento de Ingeniería Eléctrica.

## Descripción

Aplicación de visión por computador para el reconocimiento
de los doce sellos de manos de Naruto mediante una cámara
en tiempo real.

El sistema integra técnicas clásicas de procesamiento de
imágenes, MediaPipe Hand Landmarker y dos redes neuronales
entrenadas independientemente.

## Modelos utilizados

- MLP: 126 coordenadas normalizadas y 35 descriptores
  geométricos.
- CNN: regiones de interés de 128 x 128 píxeles,
  procesamiento CLAHE y un canal adicional Canny.

## Dataset

Dataset propio construido a partir de dos grabaciones.

- Muestras totales: 1064.
- Clases: 12.
- Entrenamiento: 726 muestras.
- Validación: 138 muestras.
- Prueba: 162 muestras.
- Separación temporal: 38 muestras descartadas.

## Resultados finales

| Métrica | MLP | CNN |
|---|---:|---:|
| Accuracy | 75.93% | 72.22% |
| Precision macro | 71.00% | 68.39% |
| Recall macro | 68.59% | 71.06% |
| F1-score macro | 67.78% | 67.38% |

## Instalación

Versión de Python utilizada: 3.13.9.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Ejecución

Aplicación en tiempo real:

```powershell
python jutsu_final.py
```

Presionar Q para cerrar la aplicación.

Experimentos comparativos:

```powershell
python -c "import jutsu_final as j; j.ejecutar_experimentos()"
```

Evaluación de los modelos finales:

```powershell
python -c "import jutsu_final as j; j.evaluar_modelos_finales()"
```

## Limitaciones

El sistema reconoce sellos individuales y no secuencias
completas de jutsus.

Los conjuntos de entrenamiento, validación y prueba
provienen de las mismas dos grabaciones.

La generalización ante personas nuevas no ha sido
evaluada de forma independiente.

## Asignatura

Procesamiento Digital de Imágenes - 2026.
Universidad de Concepción.