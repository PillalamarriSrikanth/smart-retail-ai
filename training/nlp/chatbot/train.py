from pathlib import Path
import pickle

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ChatbotDataset
from model import ChatbotClassifier

# ---------------------------------------
# Project Paths
# ---------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]

VOCAB_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "chatbot_vocabulary.pkl"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "chatbot_model.pt"
)

# ---------------------------------------
# Load Vocabulary
# ---------------------------------------
with open(VOCAB_PATH, "rb") as f:
    data = pickle.load(f)

vocab = data["vocab"]
tags = data["tags"]

# ---------------------------------------
# Dataset
# ---------------------------------------
dataset = ChatbotDataset()

loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=True
)

# ---------------------------------------
# Device
# ---------------------------------------
device = torch.device("cpu")

print("Using:", device)

# ---------------------------------------
# Model
# ---------------------------------------
model = ChatbotClassifier(
    vocab_size=len(vocab),
    num_classes=len(tags)
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# ---------------------------------------
# Training
# ---------------------------------------
EPOCHS = 200

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    correct = 0

    total = 0

    for inputs, labels in loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    accuracy = 100 * correct / total

    if (epoch + 1) % 20 == 0:

        print(
            f"Epoch {epoch+1}/{EPOCHS}"
            f" | Loss: {total_loss:.4f}"
            f" | Accuracy: {accuracy:.2f}%"
        )

# ---------------------------------------
# Save Model
# ---------------------------------------
torch.save(model.state_dict(), MODEL_PATH)

print("\nTraining Complete!")
print(f"Model saved to:\n{MODEL_PATH}")