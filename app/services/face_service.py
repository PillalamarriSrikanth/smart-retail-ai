from pathlib import Path
import pickle

import cv2
import numpy as np
from PIL import Image

# ---------------------------------------
# Project Paths
# ---------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "face_recognizer.yml"
)

LABEL_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "face_labels.pkl"
)

# ---------------------------------------
# Load Model
# ---------------------------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(str(MODEL_PATH))

with open(LABEL_PATH, "rb") as f:
    labels = pickle.load(f)

# ---------------------------------------
# Haar Cascade
# ---------------------------------------
cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# ---------------------------------------
# Prediction
# ---------------------------------------
def predict_face(image: Image.Image):

    image = image.convert("RGB")

    frame = np.array(image)

    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5
    )

    if len(faces) == 0:
        return {
            "prediction": "No Face Detected",
            "confidence": 0
        }

    x, y, w, h = faces[0]

    face = gray[y:y+h, x:x+w]

    face = cv2.resize(face, (200, 200))

    label, confidence = recognizer.predict(face)

    if confidence < 70:
        name = labels[label]
    else:
        name = "Unknown"

    return {
        "prediction": name,
        "confidence": round(float(confidence), 2)
    }