from pathlib import Path
import pickle
import re

import torch

from training.nlp.model import SentimentClassifier

# ---------------------------------------
# Paths
# ---------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "app" / "models" / "sentiment_model.pt"
VOCAB_PATH = PROJECT_ROOT / "app" / "models" / "vectorizer.pkl"

# ---------------------------------------
# Load Vocabulary
# ---------------------------------------
with open(VOCAB_PATH, "rb") as f:
    vocab = pickle.load(f)

# ---------------------------------------
# Load Model
# ---------------------------------------
model = SentimentClassifier(len(vocab))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

LABELS = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

# ---------------------------------------
# Prediction
# ---------------------------------------
def predict_sentiment(text: str):

    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = re.sub(r"\s+", " ", text)

    words = text.split()

    ids = [
        vocab.get(word, vocab["<UNK>"])
        for word in words
    ]

    ids = ids[:100]

    while len(ids) < 100:
        ids.append(vocab["<PAD>"])

    tensor = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():

        output = model(tensor)

        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probabilities, dim=1)

    return {
        "sentiment": LABELS[prediction.item()],
        "confidence": round(confidence.item(), 4)
    }