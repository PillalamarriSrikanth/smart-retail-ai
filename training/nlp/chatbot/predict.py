from pathlib import Path
import json
import pickle
import re

import torch

from model import ChatbotClassifier

# ---------------------------------------
# Project Paths
# ---------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "chatbot_model.pt"
)

VOCAB_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "chatbot_vocabulary.pkl"
)

INTENTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "chatbot"
    / "intents.json"
)

# ---------------------------------------
# Load Vocabulary
# ---------------------------------------
with open(VOCAB_PATH, "rb") as f:
    data = pickle.load(f)

vocab = data["vocab"]
tag_to_index = data["tags"]

index_to_tag = {v: k for k, v in tag_to_index.items()}

# ---------------------------------------
# Load Model
# ---------------------------------------
model = ChatbotClassifier(
    vocab_size=len(vocab),
    num_classes=len(tag_to_index)
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu")
)

model.eval()

# ---------------------------------------
# Load Intents
# ---------------------------------------
with open(INTENTS_PATH, "r", encoding="utf-8") as f:
    intents = json.load(f)

# ---------------------------------------
# Encode Sentence
# ---------------------------------------
def encode(text, max_length=20):

    text = text.lower()

    text = re.sub(r"[^a-zA-Z ]", "", text)

    words = text.split()

    ids = [
        vocab.get(word, vocab["<UNK>"])
        for word in words
    ]

    ids = ids[:max_length]

    while len(ids) < max_length:
        ids.append(vocab["<PAD>"])

    return torch.tensor([ids], dtype=torch.long)

# ---------------------------------------
# Chat Loop
# ---------------------------------------
print("=" * 50)
print(" Smart Retail AI Chatbot ")
print("=" * 50)
print("Type 'exit' to quit.\n")

while True:

    question = input("You : ")

    if question.lower() == "exit":
        break

    with torch.no_grad():

        output = model(encode(question))

        prediction = output.argmax(1).item()

    tag = index_to_tag[prediction]

    response = "Sorry, I don't understand."

    for intent in intents["intents"]:

        if intent["tag"] == tag:

            response = intent["responses"][0]

            break

    print("Bot :", response)
    print()