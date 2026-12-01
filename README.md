# Supervisión operativa de fraude en caja bancaria con visión computacional

Proyecto final de **Visión Computacional con Deep Learning** (Universidad Autónoma de Occidente, prof. Nicolas Llanos Neuta).

**Integrantes:** Jaiber Jhoan Obando López · Eduardo Sarmiento Pradilla

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/esarmiento1082/Supervision_operativa_fraude_bancario/blob/main/notebook/Supervision_Operativa_Fraude_Bancario_Jaiber_Obando_Eduardo_Sarmiento.ipynb)

[Ver notebook en GitHub](https://github.com/esarmiento1082/Supervision_operativa_fraude_bancario/blob/main/notebook/Supervision_Operativa_Fraude_Bancario_Jaiber_Obando_Eduardo_Sarmiento.ipynb)

## Resumen

Sistema que detecta **celulares** y **dinero** en video de una caja bancaria (entorno simulado) con **Faster R-CNN** y aplica un **motor de reglas** sobre las detecciones para generar alertas de posible fraude, con un registro de auditoría en JSON.

## Problema y objetivo

En una caja bancaria, el uso de celulares y el efectivo fuera de la zona autorizada son señales de riesgo de fraude. Revisar el video manualmente no escala. El objetivo es detectar ambos objetos y convertir las detecciones en alertas con fecha y hora que un auditor pueda revisar.

## Pipeline

```
Video de caja → Detector (Faster R-CNN) → Filtro de confianza (≥ 0.9) → Motor de reglas (ventana de 1.5 s) → Alerta en video + log JSON
```

## Dataset

- **Captura:** fotos y video propios en una caja bancaria simulada.
- **Anotación:** polígonos en formato COCO JSON, 2 clases (`celular`, `dinero`).
- **Entrenamiento/validación/prueba:** 319 imágenes anotadas (172 celulares en 165 imágenes y 609 de dinero en 294 imágenes), divididas en 223 / 48 / 48 con semilla 42.
- **Validación externa:** 80 imágenes adicionales (46 celulares y 143 de dinero) que el modelo no vio durante el entrenamiento.
- **Descarga:** [Carpeta de Google Drive](https://drive.google.com/drive/folders/1LEREbQr_1XDJklQ8YOad8gAvmfyJFq6q?usp=drive_link)

Las imágenes muestran personas identificables. Úsalas solo con fines académicos y no las redistribuyas.

### Estructura esperada en Google Drive

```
MyDrive/SOFB/
├── dataset/                 # imágenes + anotaciones.json (entrenamiento/validación/prueba)
├── validacion/              # imágenes + anotaciones.json (validación externa)
├── video_test/              # video_prueba.mp4
├── modelos/                 # pesos entrenados; se generan al ejecutar
├── video_detectado/         # se genera
└── auditoria/               # video con reglas y log JSON; se generan
```

## Modelos y resultados

Todos los modelos usan transfer learning desde COCO con la última capa reemplazada. Receta común: SGD (lr 0.005, momentum 0.9, weight decay 0.0005), StepLR (paso 7, gamma 0.1), 50 épocas y lote de 2. YOLOv8 nano se entrenó 100 épocas.

Resultados en el conjunto de prueba (48 imágenes, 107 objetos):

| Modelo | mAP@0.5 | mAP@[.5:.95] | Detección @0.5 | Precisión @0.5 | Entrenamiento (min) |
|---|---|---|---|---|---|
| **Faster R-CNN (ResNet-50)** | **0.910** | **0.617** | 87.9 % | 81.0 % | 68 |
| Mask R-CNN (ResNet-50) | 0.907 | 0.607 | 85.0 % | 75.2 % | 74 |
| Faster R-CNN (MobileNet V3) | 0.773 | 0.457 | 72.0 % | 85.6 % | 21 |
| Mask R-CNN V2 (ResNet-50) | 0.902 | 0.613 | 85.0 % | 76.5 % | 106 |
| YOLOv8 nano | 0.640 | 0.350 | n/d | n/d | 8 |

Se eligió **Faster R-CNN**: tiene la mejor mAP, entrena más rápido que las variantes Mask R-CNN y el motor de reglas solo usa cajas, no máscaras. Con el motor de reglas procesa unos 7.2 cuadros por segundo; YOLOv8 nano, unos 46 (estimado).

### Efecto del umbral de confianza (validación externa, 80 imágenes, 189 objetos)

| Umbral | Objetos detectados | Falsos positivos | Precisión |
|---|---|---|---|
| 0.3 | 162 (85.7 %) | 88 | 64.8 % |
| 0.5 | 159 (84.1 %) | 49 | 76.4 % |
| 0.7 | 155 (82.0 %) | 30 | 83.8 % |
| 0.9 | 145 (76.7 %) | 20 | 87.9 % |

El motor de reglas usa 0.9: sube la precisión 23 puntos frente a 0.3 y cuesta 9 puntos de detección.

## Motor de reglas

Parámetros: confianza mínima 0.9, ventana de 1.5 s, condición en al menos el 70 % de los cuadros de la ventana, zona de la caja (ROI) `(0.08, 0.65, 0.24, 0.98)` en coordenadas normalizadas.

| Regla | Estado | Condición |
|---|---|---|
| R1 | ALERTA | Celular detectado en al menos el 70 % de la ventana de 1.5 s |
| R2 | CRÍTICO | Efectivo y celular a menos de 0.25 de distancia normalizada |
| R3 | ALERTA | Dinero con menos del 50 % de su área dentro de la zona de la caja |

R2 tiene precedencia sobre R1 y R3. La ventana deslizante evita falsas alarmas por parpadeos del detector. Solo se registran las transiciones de estado en el log `log_auditoria_01.json` (cuadro, segundo, nivel de riesgo, regla y conteos).

### Resultado sobre el video de prueba

1 740 cuadros evaluados a 7.2 FPS. El log registra 5 eventos:

| Segundo | Estado | Regla |
|---|---|---|
| 4.96 | ALERTA | R3 · dinero fuera de caja |
| 11.62 | CRÍTICO | R2 · exposición simultánea de efectivo y celular |
| 16.58 | ALERTA | R1 · uso de celular |
| 34.90 | ALERTA | R3 · dinero fuera de caja |
| 46.79 | ALERTA | R1 · uso de celular |

## Cómo ejecutar

1. Abre el notebook en Colab con el botón de arriba y selecciona un entorno con **GPU** (Entorno de ejecución → Cambiar tipo de entorno).
2. Abre el [enlace de Drive](https://drive.google.com/drive/folders/1LEREbQr_1XDJklQ8YOad8gAvmfyJFq6q?usp=drive_link) y agrega la carpeta `SOFB` a tu unidad con **Organizar → Agregar acceso directo a Mi unidad**, o cópiala a `MyDrive/SOFB`.
3. Ejecuta las celdas en orden. Al montar Drive, autoriza el acceso cuando se solicite.
4. Las rutas están definidas en las variables `DIR_DATASET`, `JSON_DATASET`, `DIR_VALIDACION`, `JSON_VALIDACION`, `DIR_MODELOS` y `RUTA_VIDEO`. Si cambias la ubicación en Drive, edítalas.

Dependencias (se instalan en el notebook): `torch`, `torchvision`, `torchmetrics`, `pycocotools`, `opencv-python`, `ultralytics`.

## Estructura del repositorio

```
├── README.md
├── notebooks/
│   └── supervision_fraude_bancario.ipynb
├── docs/                    # capturas, diagrama del pipeline, enlace al video demostrativo
└── requirements.txt         # opcional
```

## Video demostrativo

[Ver video (máx. 3 min)](ENLACE_VIDEO)

## Limitaciones y trabajo futuro

- Los celulares pequeños u ocluidos (por ejemplo, al oído) se pierden con frecuencia.
- Una sola escena simulada y un conjunto de prueba de 48 imágenes dan métricas con alta varianza.
- La zona de la caja es un rectángulo fijo, calibrado a mano. R1 hoy cuenta cualquier celular detectado, sin filtrar por zona (el filtro está desactivado en el código).
- Faster R-CNN no corre en tiempo real (7.2 FPS).
- No se midió la precisión ni el recall de las alertas por evento, solo el desempeño del detector.
- Siguientes pasos: zona poligonal calibrable por cámara, más datos con otros ángulos e iluminación, y medir las alertas con eventos etiquetados.
