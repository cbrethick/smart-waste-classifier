"""
camera_predict.py
Run Smart Waste Classification using webcam and trained model
"""

import cv2
import numpy as np
import json
import os
from tensorflow.keras.models import load_model
import kaggle

# ==================== CONFIG ====================
MODEL_DIR = "model"
MODEL_FILE = os.path.join(MODEL_DIR, "waste_cnn_model.h5")
CLASS_MAP_FILE = os.path.join(MODEL_DIR, "class_indices.json")
IMG_SIZE = (224, 224)
KAGGLE_DATASET = "rethickcb/smart-waste-classifier-model"
# =================================================

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# Download model and class map from Kaggle if missing
if not os.path.exists(MODEL_FILE) or not os.path.exists(CLASS_MAP_FILE):
    print("Model or class map not found. Downloading from Kaggle...")

    # Set Kaggle API config (assuming kaggle.json is in project root)
    os.environ['KAGGLE_CONFIG_DIR'] = os.path.abspath(".")

    # Download and unzip dataset files into MODEL_DIR
    kaggle.api.dataset_download_files(
        KAGGLE_DATASET,
        path=MODEL_DIR,
        unzip=True
    )
    print("Download complete!")

# Load model
if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError("Model file not found even after Kaggle download.")
model = load_model(MODEL_FILE)

# Load class map
if not os.path.exists(CLASS_MAP_FILE):
    raise FileNotFoundError("Class map not found even after Kaggle download.")
with open(CLASS_MAP_FILE, "r") as f:
    class_indices = json.load(f)
idx_to_label = {v: k for k, v in class_indices.items()}

print("✅ Model loaded successfully!")
print("Classes:", idx_to_label)

# -----------------------------
# Function to preprocess frames
# -----------------------------
def preprocess_frame(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(frame_rgb, IMG_SIZE)
    arr = np.expand_dims(resized / 255.0, axis=0)
    return arr

# -----------------------------
# Open webcam and predict
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise Exception("❌ Cannot open camera. Check if another app is using it.")

print("🎥 Camera started... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture frame.")
        break

    # Prediction
    input_arr = preprocess_frame(frame)
    preds = model.predict(input_arr)
    pred_idx = np.argmax(preds)
    label = idx_to_label[pred_idx]
    confidence = preds[0][pred_idx] * 100

    # Display on frame
    text = f"{label} ({confidence:.1f}%)"
    cv2.rectangle(frame, (10,10), (400,60), (0,0,0), -1)
    cv2.putText(frame, text, (20,45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)

    cv2.imshow("♻️ Smart Waste Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Camera closed successfully.")
