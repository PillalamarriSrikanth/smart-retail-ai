from pathlib import Path
import pickle

from model import ChatbotClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[3]

VOCAB_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "chatbot_vocabulary.pkl"
)

with open(VOCAB_PATH, "rb") as f:
    data = pickle.load(f)

vocab = data["vocab"]
tags = data["tags"]

model = ChatbotClassifier(
    vocab_size=len(vocab),
    num_classes=len(tags)
)

print(model)