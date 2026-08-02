import pickle
from pathlib import Path

from model import SentimentClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]

with open(
    PROJECT_ROOT / "app" / "models" / "vectorizer.pkl",
    "rb"
) as f:

    vocab = pickle.load(f)

model = SentimentClassifier(len(vocab))

print(model)