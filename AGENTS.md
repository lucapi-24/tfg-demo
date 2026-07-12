# AGENTS.md

## What this is

Image compression research project. Backend runs TensorFlow autoencoder models exposed via Flask microservices, frontend is a React dashboard. A Go gateway routes requests to the microservices.

## Entrypoints & ports

| Component | Location | Start command | Port |
|-----------|----------|---------------|------|
| Go gateway | `backend/main.go` | `go run main.go` (from `backend/`) | 8080 |
| Microservice v2 | `backend/microservices/ai_v2.py` | `python -m microservices.ai_v2` | 8000 |
| Microservice v3 | `backend/microservices/ai_v3.py` | `python -m microservices.ai_v3` | 8001 |
| Microservice v5 | `backend/microservices/ai_v5.py` | `python -m microservices.ai_v5` | 8002 |
| Microservice hyperprior | `backend/microservices/ai_hyperprior.py` | `python -m microservices.ai_hyperprior` | 8003 |
| Frontend | `frontend/` | `npm run dev` | Vite default (5173) |

**Start order matters**: Python microservices must be running _before_ the Go gateway starts, otherwise `/health` will report them unavailable.

## Architecture

```
Frontend (React/Vite)  →  Go Gateway (:8080)  →  Flask microservices (:8000-8003)
                                                    └── TensorFlow/Keras models
```

- Go gateway (`backend/main.go`) uses standard `net/http` + `ServeMux` (gin in go.mod is unused)
- Each Flask microservice loads a `.keras` model and exposes `/`, `/models`, `/compress`
- The Go `/compress?service=<name>` endpoint forwards multipart form data to the target microservice
- Models process images in **YCbCr** color space (RGB → YCbCr conversion in all microservices).
- `MAX_INPUT_SIDE = 1920` in `ai_v2.py` controls input resizing for 1080p images.
- All microservices pad to fixed 1088×1920 canvas for XLA shape stability, then crop back.
- Frontend (`App.jsx`) hardcodes `http://localhost:8080/models` and `http://localhost:8080/compress` — no configurable backend URL.

## Model files

Model files are `.keras` in `backend/models/`. **These are not committed to the repo** (stated in README). Without them, `load_model_instance()` in each `modelv*.py` / `hyperprior_model.py` will fail at startup.

Model classes use `@tf.keras.utils.register_keras_serializable()` — required for `tf.keras.models.load_model()` to deserialize custom architectures.

## Frontend commands

All run from `frontend/`:

| Command | Action |
|---------|--------|
| `npm run dev` | Vite dev server |
| `npm run build` | Production build |
| `npm run lint` | ESLint (`.js`/`.jsx` files) |
| `npm run preview` | Preview production build |

- React 19 + Vite 8 + Tailwind CSS v4 (`@tailwindcss/vite` plugin)
- JSX (no TypeScript) — TypeScript packages in devDeps but unused
- The `eslint.config.js` uses the flat config format (`eslint/config`)

## Backend Python

- Python venv: `backend/.venv/` (Windows) or `tf_env/` at repo root (Linux)
- Dependencies: `backend/requirements.txt` (Flask, numpy, Pillow, tensorflow==2.20.0)
- `pip install -r requirements.txt` from the active venv
- Models are loaded as Python modules: `from models import modelv2` etc. (must run from `backend/` for module resolution)

### Sobre modelos y compresión

- `modelv2.py` → 5 downsampling stages (factor 32), 256 bottleneck channels, YCbCr
- `modelv5.py` / `modelv3.py` → 4 downsampling stages (factor 16), configurable bottleneck channels
- `hyperprior_model.py` → 4 downsampling stages + hyperprior encoder/decoder with softplus sigma

## Training & evaluation

**Training scripts** in `training_files/` are research code, not integrated into the pipeline:
- `training.py` — trains `modelv5` with optional perceptual loss (VGG16)
- `hyperprior_training.py` — trains `hyperprior_model`
- Both read TFRecords from `/remote-repositorio/afrodita/repo-ultra/lpetidier_tfg/data/tfrecords/` (will not exist outside the original machine)
- Both use `mixed_float16` policy and `set_memory_growth` for GPU (RTX 4060 optimized)
- Determinism enabled via `TF_CUDNN_DETERMINISTIC`, `TF_DETERMINISTIC_OPS`
- Training saves `.weights.h5` checkpoints, not `.keras` model files

**Test scripts** in `test_files/` are evaluation benchmarks:
- `compression_test.py` — evaluates `modelv3` on test TFRecords, computes PSNR/SSIM/BPP
- `hyperTest.py` — evaluates hyperprior model, same metrics
- Both save results as `.npy` files and share the same remote TFRecords dependency

## Directory layout

```
backend/
  main.go              # Go API gateway
  microservices/       # Flask microservices (ai_v2, ai_v3, ai_v5, ai_hyperprior)
  models/              # Keras model definitions + .keras weight files
  requirements.txt
  go.mod / go.sum
frontend/
  src/
    App.jsx            # Main dashboard, hardcoded backend URL
    components/        # Sidebar, DualPaneViewer, KPICards, LatentSpaceViewer, etc.
  package.json
  vite.config.js
  eslint.config.js
test_files/            # Evaluation benchmarks (remote TFRecords dependency)
training_files/        # Training scripts (remote TFRecords dependency)
tf_env/                # Linux Python venv (not in .gitignore)
```

## Gotchas

- `.keras` model files are required but not in the repo — the app won't start without them.
- Training & evaluation depend on TFRecords at a specific remote path that will not exist locally.
- The Go gateway uses `net/http` — ignore the gin dependency in `go.mod`.
- Frontend backend URL is hardcoded to `localhost:8080` — must run Go gateway.
- All microservices (`ai_v2`, `ai_v3`, `ai_v5`, `ai_hyperprior`) now perform real inference with YCbCr conversion, fixed 1088×1920 padding, GPU optimizations, and real metrics (PSNR, SSIM, BPP, latency, compression ratio, compressed size).
- No CI/CD, no Docker, no test framework, no pre-commit hooks.
- `tf_env/` at repo root is not gitignored.

## GPU inference optimizations

Applies to all microservices (`ai_v2.py`, `ai_v3.py`, `ai_v5.py`, `ai_hyperprior.py`):

- **Mixed precision** (`mixed_float16`): enables Tensor Cores on RTX 30xx+ GPUs. The output layer stays float32 (sigmoid + `dtype='float32'`).
- **XLA + `@tf.function`**: `set_jit(True)` + `encode_decode()` wrapper compiles encode+decode into a single fused graph. Recompiles on shape change.
- **Fixed input dimensions**: images are padded to **1088×1920** (model v2's native size) before feeding to the model. This gives XLA a single shape — avoids costly recompilation when image aspect ratios vary. After inference, the padding is cropped back out. PSNR/SSIM compare only the non-padded area.
- **XLA warmup**: a dummy `tf.zeros((1, 1088, 1920, 3))` call at startup primes the XLA cache so the first user request doesn't pay the compilation cost.
- **Do not modify model classes in** `models/modelv*.py` / `hyperprior_model.py` — the `.keras` files are serialized with `@tf.keras.utils.register_keras_serializable()` and depend on the exact class definition at load time. All optimizations must be at the microservice level.
