from flask import Flask, jsonify, request, send_file
from PIL import Image
import io
import models.modelv5

app = Flask(__name__)

MODELS = {
    "base64": {
        "name": "Modelo Base (64 canales)",
        "path": "models/model_perceptual_best_v5_65ch.keras",
        "loader": models.modelv5.load_model_instance,
        "model": None,
    },
    "base128": {
        "name": "Modelo Base (128 canales)",
        "path": "models/model_perceptual_best_v5_65ch_pl.keras",
        "loader": models.modelv5.load_model_instance,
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

app.run(port=8002)