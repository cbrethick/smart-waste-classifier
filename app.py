from flask import Flask, render_template, Response
import cv2
import tensorflow as tf
import numpy as np
import os
import kaggle

app = Flask(__name__)

# ----------------------------
# Model setup
# ----------------------------
MODEL_DIR = "model"
MODEL_FILE = "waste_cnn_model.h5"
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILE)

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# Download model from Kaggle if not found
if not os.path.exists(MODEL_PATH):
    print("Model not found locally. Downloading from Kaggle...")
    
    # Set Kaggle API config (assuming kaggle.json is in project root)
    os.environ['KAGGLE_CONFIG_DIR'] = os.path.abspath(".")
    
    # Download and unzip the dataset
    kaggle.api.dataset_download_files(
        "rethickcb/smart-waste-classifier-model",
        path=MODEL_DIR,
        unzip=True
    )
    print("Download complete!")

# Load the trained model
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# Define your class labels (adjust according to your dataset)
CLASS_NAMES = ['Cardboard', 'Food Organics', 'Glass', 'Metal', 
               'Miscellaneous Trash', 'Paper', 'Plastic', 'Textile Trash', 'Vegetation']

# ----------------------------
# Camera setup
# ----------------------------
camera = cv2.VideoCapture(0)

def preprocess_frame(frame):
    # Resize frame to model input size
    img = cv2.resize(frame, (224, 224))
    img = img / 255.0  # normalize
    img = np.expand_dims(img, axis=0)
    return img

def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)

            # Predict
            img = preprocess_frame(frame)
            preds = model.predict(img)
            class_idx = np.argmax(preds[0])
            label = CLASS_NAMES[class_idx]

            # Put label on frame
            cv2.putText(frame, f"Prediction: {label}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Encode frame as JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ----------------------------
# Flask routes
# ----------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ----------------------------
# Run Flask app
# ----------------------------
if __name__ == '__main__':
    app.run(debug=True)
