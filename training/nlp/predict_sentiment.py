from pathlib import Path
import pickle
import re

import torch

from model import SentimentClassifier

# ---------------------------------------
# Paths
# ---------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "sentiment_model.pt"
)

VOCAB_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "vectorizer.pkl"
)

# ---------------------------------------
# Load Vocabulary
# ---------------------------------------
with open(VOCAB_PATH, "rb") as f:
    vocab = pickle.load(f)

# ---------------------------------------
# Load Model
# ---------------------------------------
model = SentimentClassifier(len(vocab))

model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu")
)

model.eval()

# ---------------------------------------
# Text Cleaning
# ---------------------------------------
def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+", "", text)

    text = re.sub(r"[^a-zA-Z ]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()

# ---------------------------------------
# Encoding
# ---------------------------------------
def encode(text, max_length=100):

    tokens = clean_text(text).split()

    ids = []

    for token in tokens:
        ids.append(
            vocab.get(token, vocab["<UNK>"])
        )

    ids = ids[:max_length]

    while len(ids) < max_length:
        ids.append(vocab["<PAD>"])

    return torch.tensor([ids], dtype=torch.long)

# ---------------------------------------
# Labels
# ---------------------------------------
labels = {
    0: "Negative 😠",
    1: "Neutral 😐",
    2: "Positive 😊"
}

# ---------------------------------------
# Prediction Loop
# ---------------------------------------
print("Retail Sentiment Analyzer")
print("Type 'exit' to quit.\n")

while True:

    review = input("Customer Review: ")

    if review.lower() == "exit":
        break

    with torch.no_grad():

        output = model(encode(review))

        prediction = output.argmax(1).item()

    print("\nPrediction:", labels[prediction])
    print("-" * 40)