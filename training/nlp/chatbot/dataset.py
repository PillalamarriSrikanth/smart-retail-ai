from pathlib import Path

PROJECT_ROOT = ...

INTENTS_PATH = ...


from pathlib import Path
import json
import pickle
import re
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset

# ---------------------------------
# Project Paths
# ---------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]

INTENTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "chatbot"
    / "intents.json"
)

VOCAB_PATH = (
    PROJECT_ROOT
    / "app"
    / "models"
    / "chatbot_vocabulary.pkl"
)

# ---------------------------------
# Load Intents
# ---------------------------------
print("Project Root:", PROJECT_ROOT)
print("Intents Path:", INTENTS_PATH)
with open(INTENTS_PATH, "r", encoding="utf-8") as f:
    intents = json.load(f)

counter = Counter()

patterns = []
labels = []

tag_to_index = {}

# ---------------------------------
# Build Vocabulary
# ---------------------------------
for intent in intents["intents"]:

    tag = intent["tag"]

    if tag not in tag_to_index:
        tag_to_index[tag] = len(tag_to_index)

    for sentence in intent["patterns"]:

        sentence = sentence.lower()

        sentence = re.sub(r"[^a-zA-Z ]", "", sentence)

        words = sentence.split()

        counter.update(words)

        patterns.append(words)

        labels.append(tag_to_index[tag])

vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, _ in counter.items():
    vocab[word] = len(vocab)

# Save vocabulary
with open(VOCAB_PATH, "wb") as f:
    pickle.dump(
        {
            "vocab": vocab,
            "tags": tag_to_index
        },
        f
    )

print("Vocabulary Size :", len(vocab))
print("Intent Classes :", len(tag_to_index))

# ---------------------------------
# Dataset
# ---------------------------------
class ChatbotDataset(Dataset):

    def __init__(self, max_length=20):

        self.max_length = max_length

    def __len__(self):

        return len(patterns)

    def encode(self, words):

        ids = []

        for word in words:
            ids.append(
                vocab.get(word, vocab["<UNK>"])
            )

        ids = ids[:self.max_length]

        while len(ids) < self.max_length:
            ids.append(vocab["<PAD>"])

        return ids

    def __getitem__(self, idx):

        x = torch.tensor(
            self.encode(patterns[idx]),
            dtype=torch.long
        )

        y = torch.tensor(
            labels[idx],
            dtype=torch.long
        )

        return x, y