# Clip-YOLO — Detector y Recortador de Clips Superpuestos

Aplicación web móvil que detecta automáticamente el clip superpuesto en un vídeo (estilo TikTok/Reels), permite editar el recorte con precisión y re-entrena el modelo YOLO con cada vídeo procesado.

---

## Flujo de trabajo

```
Subir .mp4  →  Extraer frame  →  Detectar clip (YOLO/heurística)
     →  Editor táctil  →  Confirmar recorte  →  FFmpeg crop .mp4
     →  Guardar anotación YOLO  →  (Opcional) Re-entrenar modelo
```

---

## Instalación rápida

### Requisitos previos
- Python 3.10+
- FFmpeg (`brew install ffmpeg` / `apt install ffmpeg`)

```bash
# 1. Clonar e instalar dependencias
pip install -r requirements.txt

# 2. Arrancar el servidor
python backend/main.py
# → Abre http://localhost:8000
```

### Con Docker
```bash
docker compose up --build
# → Abre http://localhost:8000
```

---

## Estructura del proyecto

```
Clip-YOLO/
├── backend/
│   ├── main.py               # API FastAPI (upload, process, training)
│   ├── detector.py           # Detección: YOLO custom > YOLO pretrain > heurística
│   ├── video_processor.py    # Extracción de frames + FFmpeg crop
│   └── annotation_manager.py # Guardado de etiquetas YOLO + data.yaml
├── frontend/
│   ├── index.html            # UI móvil paso a paso
│   ├── style.css             # Dark theme responsive
│   └── app.js                # Editor de bounding box con handles táctiles
├── training/
│   ├── train.py              # Script standalone de entrenamiento YOLOv11n
│   └── export_model.py       # Exportar a ONNX/TFLite/CoreML
├── dataset/
│   ├── images/{train,val}/   # Frames extraídos (auto-rellenado)
│   ├── labels/{train,val}/   # Anotaciones .txt formato YOLO
│   └── data.yaml             # Config del dataset (auto-generado)
├── uploads/                  # Vídeos subidos (temporal)
├── outputs/                  # Vídeos recortados
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## API endpoints

| Método | Ruta              | Descripción |
|--------|-------------------|-------------|
| POST   | `/upload`         | Sube MP4, extrae frame, detecta clip |
| POST   | `/process`        | Confirma bbox, recorta vídeo, guarda anotación |
| GET    | `/download/{id}`  | Descarga el vídeo recortado |
| GET    | `/dataset/stats`  | Estadísticas del dataset |
| POST   | `/training/start` | Inicia fine-tuning YOLOv11n en background |
| GET    | `/training/status`| Progreso del entrenamiento |

---

## Formato de anotaciones YOLO generadas

Por cada vídeo procesado se guardan automáticamente:

```
dataset/images/train/<job_id>.png     ← frame extraído
dataset/labels/train/<job_id>.txt     ← clase cx cy w h (normalizados)
dataset/data.yaml                     ← config del dataset
```

Ejemplo de `labels/train/abc123.txt`:
```
0 0.500000 0.450000 0.560000 0.620000
```
*(clase=0 "clip", cx, cy, w, h en [0,1])*

---

## Entrenamiento

### Desde la web app
1. Procesa al menos 5 vídeos.
2. En la pantalla de resultado aparece el botón **"Entrenar YOLOv11n"**.
3. El entrenamiento se ejecuta en background; el progreso se muestra en tiempo real.

### Desde la terminal
```bash
python training/train.py --epochs 50 --batch 8 --imgsz 640
```

El modelo entrenado se guarda en:
```
training/runs/detect/clip_model/weights/best.pt
```
Y se usa **automáticamente** en futuras detecciones.

### Exportar para producción
```bash
python training/export_model.py --format onnx
python training/export_model.py --format tflite
```

---

## Comando de entrenamiento equivalente (ultralytics CLI)

```bash
yolo task=detect mode=train \
     model=yolo11n.pt \
     data=dataset/data.yaml \
     epochs=50 imgsz=640 batch=8 \
     name=clip_model \
     project=training/runs/detect
```

---

## Modelo y clases

| Clase | ID | Descripción |
|-------|----|-------------|
| clip  | 0  | Región del clip superpuesto en el vídeo |

Modelo base: **YOLOv11n** (`yolo11n.pt`) — el nano más reciente de Ultralytics, optimizado para velocidad en móvil.
