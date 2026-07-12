from flask import Flask, jsonify, request
from PIL import Image, ImageOps
import io
import time
import base64
import gzip
import numpy as np
import tensorflow as tf
import models.hyperprior_model

gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

tf.config.optimizer.set_jit(True)
tf.keras.mixed_precision.set_global_policy('mixed_float16')


def rgb_to_ycbcr(image_np):
    image_np = image_np.astype(np.float32) / 255.0
    r, g, b = image_np[..., 0], image_np[..., 1], image_np[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    ycbcr = np.stack([y, cb, cr], axis=-1)
    return np.clip(ycbcr, 0.0, 1.0)


def ycbcr_to_rgb(image_np):
    image_np = image_np.astype(np.float32)
    y = image_np[..., 0]
    cb = image_np[..., 1] - 0.5
    cr = image_np[..., 2] - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0)

app = Flask(__name__)

MODELS = {
    "latent32_hyper16_b002": {
        "name": "32 canales latentes, Hyperprior 16 (β = 0.02)",
        "path": "models/model_hyperprior_best_beta020.keras",
        "loader": models.hyperprior_model.load_model_instance,
        "model": None,
    },
    "latent32_hyper16_b008": {
        "name": "32 canales latentes, Hyperprior 16 (β = 0.08)",
        "path": "models/model_hyperprior_best_beta008.keras",
        "loader": models.hyperprior_model.load_model_instance,
        "model": None,
    },
    "hyper128_192": {
        "name": "128 canales, Hyperprior 192",
        "path": "models/model_hyperprior_best.keras",
        "loader": models.hyperprior_model.load_model_instance,
        "model": None,
    }
}

print("Importados correctamente")


def warmup_models():
    for model_info in MODELS.values():
        if model_info["model"] is None:
            try:
                model_info["model"] = model_info["loader"](model_info["path"])
            except Exception as exc:
                print(f"No se pudo precargar el modelo {model_info['path']}: {exc}")


warmup_models()

MODEL_H, MODEL_W = 1088, 1920


@tf.function
def encode_decode(model, image_tensor):
    z = model.encode_main(image_tensor)
    zh = model.encode_hyper(z)
    z_quantized = tf.round(z)
    zh_quantized = tf.round(zh)
    reconstruction = model.decode_main(z_quantized)
    return z_quantized, zh_quantized, tf.clip_by_value(reconstruction, 0.0, 1.0)


try:
    dummy = tf.zeros((1, MODEL_H, MODEL_W, 3))
    for m in MODELS.values():
        if m["model"] is not None:
            encode_decode(m["model"], dummy)
            break
    print("XLA warmup complete")
except Exception as e:
    print(f"XLA warmup skipped: {e}")


@app.route("/")
def home():
    return "Hola desde Flask"


@app.route("/models", methods=["GET"])
def get_models():
    return jsonify([
        {
            "id": model_id,
            "name": info["name"]
        }
        for model_id, info in MODELS.items()
    ])


@app.route("/compress", methods=["POST"])
def compress():
    image_file = request.files.get("image")
    model_name = request.form.get("model")

    if image_file is None or model_name is None:
        return jsonify({"error": "Missing image or model"}), 400

    model_info = MODELS.get(model_name)
    if model_info is None:
        return jsonify({"error": "Unknown model"}), 400

    if model_info["model"] is None:
        model_info["model"] = model_info["loader"](model_info["path"])

    start_time = time.time()

    image_data = image_file.read()
    image_stream = io.BytesIO(image_data)
    image = ImageOps.exif_transpose(Image.open(image_stream).convert("RGB"))
    original_size = image.size
    image = ImageOps.contain(image, (MODEL_W, MODEL_H))
    resized_w, resized_h = image.size

    rgb_gt_float = np.array(image, dtype=np.float32) / 255.0

    canvas = Image.new('RGB', (MODEL_W, MODEL_H), (0, 0, 0))
    offset_x = (MODEL_W - resized_w) // 2
    offset_y = (MODEL_H - resized_h) // 2
    canvas.paste(image, (offset_x, offset_y))

    image_np = np.array(canvas, dtype=np.float32)
    image_np = rgb_to_ycbcr(image_np)
    image_tensor = tf.convert_to_tensor(image_np[None, ...])

    latent, zh_latent, reconstruction = encode_decode(model_info["model"], image_tensor)

    recon_np = reconstruction[0].numpy()
    recon_np = recon_np[offset_y:offset_y + resized_h, offset_x:offset_x + resized_w, :]
    reconstruction_rgb = ycbcr_to_rgb(recon_np)
    reconstruction_np_uint8 = np.array(reconstruction_rgb * 255.0, dtype=np.uint8)
    reconstructed_image = Image.fromarray(reconstruction_np_uint8, mode="RGB")
    reconstructed_image = reconstructed_image.resize(original_size, Image.Resampling.BICUBIC)

    elapsed = time.time() - start_time

    rgb_gt_tensor = tf.convert_to_tensor(rgb_gt_float[None, ...])
    rgb_pred_tensor = tf.convert_to_tensor(reconstruction_rgb[None, ...])
    psnr_val = tf.image.psnr(rgb_gt_tensor, rgb_pred_tensor, max_val=1.0).numpy().item()
    ssim_val = tf.image.ssim(rgb_gt_tensor, rgb_pred_tensor, max_val=1.0).numpy().item()

    latent_np = latent.numpy().astype(np.float16)
    l_min, l_max = latent_np.min(), latent_np.max()
    latent_uint8 = (255 * (latent_np - l_min) / (l_max - l_min + 1e-5)).astype(np.uint8)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode='wb') as gz_f:
        gz_f.write(latent_uint8.tobytes())
    gzip_size = buf.tell()
    total_pixels = resized_w * resized_h
    bpp_val = round((gzip_size * 8) / total_pixels, 4)

    print(f"Compresión completada en {elapsed:.2f}s — PSNR: {psnr_val:.2f}, SSIM: {ssim_val:.4f}, BPP: {bpp_val}")

    latent_abs = np.abs(latent_np[0])
    spatial_map = latent_abs.mean(axis=-1)
    s_min, s_max = spatial_map.min(), spatial_map.max()
    norm = (spatial_map - s_min) / (s_max - s_min + 1e-8)
    rgb = np.zeros((*norm.shape, 3), dtype=np.uint8)
    rgb[..., 1] = (norm * 200).astype(np.uint8)
    rgb[..., 2] = (norm * 255).astype(np.uint8)
    heatmap_img = Image.fromarray(rgb, 'RGB')
    heatmap_buf = io.BytesIO()
    heatmap_img.save(heatmap_buf, format='PNG')
    latent_map_b64 = base64.b64encode(heatmap_buf.getvalue()).decode('utf-8')

    # --- Hyper latent heatmap ---
    zh_np = zh_latent.numpy().astype(np.float16)
    zh_abs = np.abs(zh_np[0])
    zh_spatial = zh_abs.mean(axis=-1)
    zh_min, zh_max = zh_spatial.min(), zh_spatial.max()
    zh_norm = (zh_spatial - zh_min) / (zh_max - zh_min + 1e-8)
    zh_rgb = np.zeros((*zh_norm.shape, 3), dtype=np.uint8)
    zh_rgb[..., 1] = (zh_norm * 200).astype(np.uint8)
    zh_rgb[..., 2] = (zh_norm * 255).astype(np.uint8)
    zh_heatmap = Image.fromarray(zh_rgb, 'RGB')
    zh_buf = io.BytesIO()
    zh_heatmap.save(zh_buf, format='PNG')
    zh_latent_map_b64 = base64.b64encode(zh_buf.getvalue()).decode('utf-8')

    uncompressed_size = total_pixels * 3
    compression_ratio = round(uncompressed_size / gzip_size, 2) if gzip_size > 0 else 0

    output = io.BytesIO()
    reconstructed_image.save(output, format="PNG")
    img_base64 = base64.b64encode(output.getvalue()).decode('utf-8')

    return jsonify({
        "image": img_base64,
        "metrics": {
            "psnr": psnr_val,
            "ssim": ssim_val,
            "bpp": bpp_val,
            "latency_ms": round(elapsed * 1000, 2),
            "compression_ratio": compression_ratio,
            "compressed_size": gzip_size,
        },
        "latent_map": latent_map_b64,
        "latent_shape": [latent_np.shape[1], latent_np.shape[2], latent_np.shape[3]],
        "zh_latent_map": zh_latent_map_b64,
        "zh_latent_shape": [zh_np.shape[1], zh_np.shape[2], zh_np.shape[3]],
    })


app.run(port=8003)
