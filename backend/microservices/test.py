from models import modelv2
from models import modelv5

model = modelv2.load_model_instance(
    "models/model_perceptual_best_v2.keras"
)

print("OK")