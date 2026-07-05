# TFG Test

Proyecto de backend y frontend para compresión / inferencia de imágenes con modelos TensorFlow.

## Estructura principal

- `backend/`: servidor Flask y modelos TensorFlow.
- `frontend/`: aplicación web con Vite y React.

## Requisitos

### Backend

1. Activar el entorno virtual:
   ```powershell
   cd backend
   .\.venv\Scripts\Activate.ps1
   ```
2. Instalar dependencias:
   ```powershell
   pip install -r requirements.txt
   ```

> Nota: el `tensorflow` instalado en `.venv` actual no incluye soporte GPU. Si quieres usar GPU, instala una versión de TensorFlow compatible con CUDA.

### Frontend

1. Ir a la carpeta frontend:
   ```powershell
   cd frontend
   ```
2. Instalar dependencias:
   ```powershell
   npm install
   ```

## Cómo ejecutar

### Backend

Desde `backend/`:
```powershell
python -m microservices.ai_v2
```

El servidor Flask quedará expuesto en `http://127.0.0.1:5000`.

### Frontend

Desde `frontend/`:
```powershell
npm run dev
```

Luego abre la dirección que muestra Vite en el navegador.

## Archivos clave

- `backend/microservices/ai_v2.py`: servidor Flask para inferencia con el modelo `model_perceptual_best_v2.keras`.
- `backend/models/modelv2.py`: definición del modelo TensorFlow.
- `backend/requirements.txt`: dependencias Python del backend.
- `frontend/package.json`: dependencias del frontend.

## Notas

- No se incluyen modelos `.keras` en el repositorio.
- Si usas imágenes 1080p, el backend actualmente redimensiona la entrada antes de inferir. Ajusta `MAX_INPUT_SIDE` en `backend/microservices/ai_v2.py` si necesitas procesar resoluciones mayores.
