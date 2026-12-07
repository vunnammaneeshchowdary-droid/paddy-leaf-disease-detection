from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import io
from PIL import Image

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Load trained MobileNetV2 model
model = tf.keras.models.load_model("paddy_model.keras")
print("✅ Model loaded.")

IMG_SIZE = 224

# EXACT order from training: ['blast', 'brownspot', 'healthy', 'hispa']
class_names = [
    "blast",
    "brownspot",
    "healthy",
    "hispa"
]

remedies = {
    "healthy": "No treatment needed. Crop looks fine.",
    "blast": "Spray Tricyclazole 0.6 g or Isoprothiolane 2 ml per liter of water.",
    "brownspot": "Spray Mancozeb 2 g per liter; ensure balanced fertilizer and good drainage.",
    "hispa": "Spray Cartap hydrochloride 1 g or other recommended insecticide; maintain proper spacing and avoid excess nitrogen."
}


@app.route("/")
def index_page():
    # Serve index.html from same folder
    return send_from_directory(".", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Invalid image: {str(e)}"}), 400

    # --- Improved preprocessing for any input image ---

    # 1) Remove empty borders (useful for screenshots)
    bbox = img.getbbox()
    if bbox is not None:
        img = img.crop(bbox)

    # 2) Center-crop to square to avoid heavy distortion
    w, h = img.size
    min_side = min(w, h)
    left = (w - min_side) // 2
    top = (h - min_side) // 2
    img = img.crop((left, top, left + min_side, top + min_side))

    # 3) Resize to model input size
    img = img.resize((IMG_SIZE, IMG_SIZE))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # --- Prediction ---
    prediction = model.predict(img_array, verbose=0)
    confidence = float(np.max(prediction))
    pred_index = int(np.argmax(prediction))

    if pred_index >= len(class_names):
        pred_index = len(class_names) - 1

    predicted_class = class_names[pred_index]

    CONF_THRESHOLD = 0.50  # 50%

    if confidence < CONF_THRESHOLD:
        status = "Healthy"
        disease = "healthy"
        remedy_text = remedies["healthy"]
    else:
        status = "Healthy" if predicted_class == "healthy" else "Unhealthy"
        disease = predicted_class
        remedy_text = remedies.get(predicted_class, "No specific remedy set yet.")

    return jsonify({
        "crop": "Paddy (Rice)",
        "status": status,
        "disease": disease,
        "confidence": confidence,
        "remedy": remedy_text
    })


if __name__ == "__main__":
    app.run(port=5001, debug=True)
