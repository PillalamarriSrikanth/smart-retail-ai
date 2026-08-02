from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from model import create_model

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# FashionMNIST Classes
# -----------------------------
classes = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5]
    )
])

# -----------------------------
# Load Model
# -----------------------------
model = create_model()

MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "app"
    / "models"
    / "product_classifier.pt"
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.to(device)
model.eval()

# -----------------------------
# Test Image
# -----------------------------
IMAGE_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "products"
    / "nike1.jpg"
)

image = Image.open(IMAGE_PATH)

image = transform(image)

image = image.unsqueeze(0)

image = image.to(device)

# -----------------------------
# Prediction
# -----------------------------
with torch.no_grad():

    output = model(image)

    probabilities = F.softmax(output, dim=1)

    confidence, prediction = torch.max(probabilities, 1)

print("\nPrediction")

print("--------------------")

print("Class :", classes[prediction.item()])

print("Confidence :", f"{confidence.item()*100:.2f}%")