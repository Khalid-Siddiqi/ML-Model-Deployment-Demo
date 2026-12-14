import base64
import io
import os
import random

import joblib
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

# Paths relative to this file, so it works no matter where the server is started from
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the saved model bundle
bundle = joblib.load(os.path.join(BASE_DIR, "model_bundle.joblib"))
model = bundle["model"]
names = bundle["target_names"]
X_test = bundle["X_test"]
y_test = bundle["y_test"]
height, width = bundle["image_shape"]  # (50, 37)

# Flask also serves the frontend folder
app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "..", "frontend"), static_url_path="")


@app.after_request
def allow_cors(response):
    # Lets the frontend call the API even when opened as a plain file
    response.headers["Access-Control-Allow-Origin"] = "*"
    return response


def to_base64(pixels):
    # Turn a row of pixels (0-1) into a PNG image the browser can show
    img = Image.fromarray((pixels.reshape(height, width) * 255).astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.route("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Read the uploaded photo, make it grey, resize to 37x50, scale to 0-1
    file = request.files["image"]
    img = Image.open(file).convert("L").resize((width, height))
    pixels = np.array(img, dtype="float32").flatten() / 255.0

    pred = model.predict([pixels])[0]
    return jsonify({"prediction": str(names[pred]), "image": to_base64(pixels)})


@app.route("/random")
def random_test():
    # Pick a random face from the test set the model was evaluated on
    i = random.randrange(len(X_test))
    pred = model.predict([X_test[i]])[0]
    return jsonify({
        "prediction": str(names[pred]),
        "actual": str(names[y_test[i]]),
        "image": to_base64(X_test[i]),
    })


if __name__ == "__main__":
    # Local run only. On Render the app is started by gunicorn (see render.yaml)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
