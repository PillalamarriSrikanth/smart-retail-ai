from pathlib import Path

import torch

from dataset import test_loader
from model import create_model


# --------------------------
# Device
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------
# Load Model
# --------------------------
model = create_model()

MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "app"
    / "models"
    / "product_classifier.pt"
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)

model.eval()

# --------------------------
# Evaluation
# --------------------------
correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"\nTest Accuracy: {accuracy:.2f}%")