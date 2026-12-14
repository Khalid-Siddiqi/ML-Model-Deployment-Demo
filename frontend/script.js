// Same server that serves this page (works locally and on Render).
// If index.html is opened directly as a file, fall back to the local Flask server.
const API = location.protocol === "file:" ? "http://127.0.0.1:5000" : "";

const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const result = document.getElementById("result");

// Upload a photo and get a prediction
document.getElementById("predictBtn").onclick = async () => {
  if (!fileInput.files[0]) {
    result.textContent = "Please choose an image first.";
    return;
  }

  const formData = new FormData();
  formData.append("image", fileInput.files[0]);

  result.textContent = "Predicting...";
  const res = await fetch(API + "/predict", { method: "POST", body: formData });
  const data = await res.json();

  preview.src = data.image;
  result.textContent = "Prediction: " + data.prediction;
};

// Get a random face from the test set
document.getElementById("randomBtn").onclick = async () => {
  result.textContent = "Predicting...";
  const res = await fetch(API + "/random");
  const data = await res.json();

  preview.src = data.image;
  result.textContent = "Prediction: " + data.prediction + "  |  Actual: " + data.actual;
};
