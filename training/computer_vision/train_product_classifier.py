from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from dataset import train_loader
from model import create_model


# -----------------------------
# Device Configuration
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using Device: {device}")

# -----------------------------
# Create Model
# -----------------------------
model = create_model()
model.to(device)

# -----------------------------
# Loss Function
# -----------------------------
criterion = nn.CrossEntropyLoss()

# -----------------------------
# Optimizer
# -----------------------------
optimizer = optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)

# -----------------------------
# Training
# -----------------------------
epochs = 5

model.train()

for epoch in range(epochs):

    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {running_loss/len(train_loader):.4f}"
    )

# -----------------------------
# Save Model
# -----------------------------
MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "app"
    / "models"
    / "product_classifier.pt"
)

torch.save(model.state_dict(), MODEL_PATH)

print("\nModel Saved Successfully!")
print(MODEL_PATH)