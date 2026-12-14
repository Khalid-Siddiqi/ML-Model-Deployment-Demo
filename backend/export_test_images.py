# Saves the test faces from the model bundle as PNG files you can upload on the website
import os

import joblib
from PIL import Image

bundle = joblib.load("model_bundle.joblib")
X_test = bundle["X_test"]
y_test = bundle["y_test"]
names = bundle["target_names"]
height, width = bundle["image_shape"]  # (50, 37)

folder = "../test_images"
os.makedirs(folder, exist_ok=True)

for i in range(len(X_test)):
    pixels = (X_test[i].reshape(height, width) * 255).astype("uint8")
    img = Image.fromarray(pixels)
    img = img.resize((width * 4, height * 4), Image.NEAREST)  # make it 4x bigger so it is easy to see

    name = str(names[y_test[i]]).replace(" ", "_")
    img.save(f"{folder}/{i:03d}_{name}.png")

print("Saved", len(X_test), "images to", folder)
