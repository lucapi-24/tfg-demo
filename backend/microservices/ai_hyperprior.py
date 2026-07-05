from flask import Flask, jsonify, request, send_file
from PIL import Image
import io
import models.hyperprior_model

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

    image_stream = io.BytesIO(image_file.read())
    image = Image.open(image_stream).convert("RGB")

    output = io.BytesIO()
    image.save(output, format="PNG")
    output.seek(0)

    return send_file(
        output,
        mimetype="image/png",
        as_attachment=False,
        download_name="compressed.png"
    )

app.run(port=8003)