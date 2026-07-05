from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps
import io
import time
import numpy as np
import tensorflow as tf
import models.modelv2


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

MAX_INPUT_SIDE = 1920

MODELS = {
    "base256_v1": {
        "name": "Modelo Base (256 canales) V1",
        "path": "models/model_perceptual_best_v2.keras",
        "loader": models.modelv2.load_model_instance,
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
    image_stream = io.BytesIO(image_file.read())
    image = ImageOps.exif_transpose(Image.open(image_stream).convert("RGB"))
    original_size = image.size
    image = ImageOps.contain(image, (MAX_INPUT_SIDE, MAX_INPUT_SIDE))

    image_np = np.array(image, dtype=np.float32)
    image_np = rgb_to_ycbcr(image_np)
    image_tensor = tf.convert_to_tensor(image_np[None, ...])

    latent = model_info["model"].encode(image_tensor)
    reconstruction = model_info["model"].decode(latent)
    reconstruction = tf.clip_by_value(reconstruction, 0.0, 1.0)

    reconstruction_np = np.array(reconstruction[0].numpy(), dtype=np.float32)
    reconstruction_rgb = ycbcr_to_rgb(reconstruction_np)
    reconstruction_np = np.array(reconstruction_rgb * 255.0, dtype=np.uint8)
    reconstructed_image = Image.fromarray(reconstruction_np, mode="RGB")
    reconstructed_image = reconstructed_image.resize(original_size, Image.Resampling.BICUBIC)

    elapsed = time.time() - start_time
    print(f"Compresión completada en {elapsed:.2f}s para {image.size}")

    output = io.BytesIO()
    reconstructed_image.save(output, format="PNG")
    output.seek(0)

    return send_file(
        output,
        mimetype="image/png",
        as_attachment=False,
        download_name="compressed.png"
    )


app.run(port=8000)