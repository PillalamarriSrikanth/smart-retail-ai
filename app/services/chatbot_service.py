from pathlib import Path
import json
import pickle
import re

import torch

from training.nlp.chatbot.model import ChatbotClassifier

# ---------------------------------------
# Paths
# ---------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "app" / "models" / "chatbot_model.pt"
VOCAB_PATH = PROJECT_ROOT / "app" / "models" / "chatbot_vocabulary.pkl"
INTENTS_PATH = PROJECT_ROOT / "data" / "chatbot" / "intents.json"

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
# Prediction
# ---------------------------------------
def chatbot_reply(message: str):

    message = message.lower()
    message = re.sub(r"[^a-zA-Z ]", "", message)

    words = message.split()

    ids = [
        vocab.get(word, vocab["<UNK>"])
        for word in words
    ]

    ids = ids[:20]

    while len(ids) < 20:
        ids.append(vocab["<PAD>"])

    tensor = torch.tensor([ids], dtype=torch.long)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)

    tag = index_to_tag[prediction.item()]

    response = "Sorry, I didn't understand that."

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            response = intent["responses"][0]
            break

    return {
        "intent": tag,
        "response": response,
        "confidence": round(confidence.item(), 4)
    }