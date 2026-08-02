from pathlib import Path
import pickle

import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from dataset import ReviewDataset
from model import SentimentClassifier

# ---------------------------------------
# Project Paths
# ---------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "reviews"
    / "clean_reviews.csv"
)

VOCAB_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "vectorizer.pkl"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "sentiment_model.pt"
)

# ---------------------------------------
# Device
# ---------------------------------------
device = torch.device("cpu")

print("Using:", device)

# ---------------------------------------
# Load Data
# ---------------------------------------
df = pd.read_csv(DATASET_PATH)

with open(VOCAB_PATH, "rb") as f:
    vocab = pickle.load(f)

train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["Sentiment"]
)

train_dataset = ReviewDataset(train_df, vocab)
val_dataset = ReviewDataset(val_df, vocab)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64
)

# ---------------------------------------
# Model
# ---------------------------------------
model = SentimentClassifier(
    vocab_size=len(vocab)
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# ---------------------------------------
# Training
# ---------------------------------------
EPOCHS = 10

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0

    correct = 0

    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    train_accuracy = 100 * correct / total

    print(
        f"Epoch {epoch+1}/{EPOCHS}"
        f"  Loss={running_loss:.3f}"
        f"  Accuracy={train_accuracy:.2f}%"
    )

# ---------------------------------------
# Save Model
# ---------------------------------------
torch.save(model.state_dict(), MODEL_PATH)

print("\nTraining Complete!")

print(f"Model saved to:\n{MODEL_PATH}")