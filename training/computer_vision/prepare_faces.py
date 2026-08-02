from pathlib import Path
import cv2
import pickle
import numpy as np

# -----------------------------
# Project Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    PROJECT_ROOT
    / "data"
    / "faces"
    / "lfw-small"
)

MODEL_DIR = PROJECT_ROOT / "app" / "models"
MODEL_DIR.mkdir(exist_ok=True)

print("Dataset Path:", DATASET)
print("Dataset Exists:", DATASET.exists())

# -----------------------------
# Read Dataset
# -----------------------------
faces = []
labels = []

label_map = {}
current_label = 0

print("\nReading Dataset...\n")

for person in sorted(DATASET.iterdir()):

    if not person.is_dir():
        continue

    print(person.name)

    label_map[current_label] = person.name

    image_files = (
        list(person.glob("*.jpg"))
        + list(person.glob("*.jpeg"))
        + list(person.glob("*.png"))
    )

    for image_path in image_files:

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # LFW images are already aligned
        face = cv2.resize(gray, (200, 200))

        faces.append(face)
        labels.append(current_label)

    current_label += 1

print("\n--------------------------------")
print("Dataset Loaded Successfully")
print("--------------------------------")

print(f"People Loaded : {len(label_map)}")
print(f"Faces Loaded  : {len(faces)}")

# -----------------------------
# Train LBPH
# -----------------------------
recognizer = cv2.face.LBPHFaceRecognizer_create()

labels = np.array(labels, dtype=np.int32)

recognizer.train(faces, labels)

recognizer.save(str(MODEL_DIR / "face_recognizer.yml"))
# -----------------------------
# Save Label Mapping
# -----------------------------
with open(MODEL_DIR / "face_labels.pkl", "wb") as f:
    pickle.dump(label_map, f)

print("Label mapping saved successfully.")
print("Number of Labels:", len(label_map))

with open(MODEL_DIR / "face_labels.pkl", "wb") as f:
    pickle.dump(label_map, f)

print("\nTraining Complete!")
print("Model saved successfully.")