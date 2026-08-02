from pathlib import Path
import pandas as pd
import pickle
from collections import Counter
from torch.utils.data import Dataset
import torch

# ---------------------------------
# Project Paths
# ---------------------------------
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

# ---------------------------------
# Load Dataset
# ---------------------------------
df = pd.read_csv(DATASET_PATH)

# ---------------------------------
# Build Vocabulary
# ---------------------------------
counter = Counter()

for sentence in df["Review Text"]:
    counter.update(sentence.split())

vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, _ in counter.items():
    vocab[word] = len(vocab)

# Save vocabulary
with open(VOCAB_PATH, "wb") as f:
    pickle.dump(vocab, f)

print(f"Vocabulary Size : {len(vocab)}")

# ---------------------------------
# Dataset Class
# ---------------------------------
class ReviewDataset(Dataset):

    def __init__(self, dataframe, vocab, max_length=100):

        self.df = dataframe
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self):

        return len(self.df)

    def encode(self, text):

        tokens = text.split()

        ids = []

        for token in tokens:
            ids.append(
                self.vocab.get(token, self.vocab["<UNK>"])
            )

        ids = ids[:self.max_length]

        while len(ids) < self.max_length:
            ids.append(self.vocab["<PAD>"])

        return ids

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        x = torch.tensor(
            self.encode(row["Review Text"]),
            dtype=torch.long
        )

        y = torch.tensor(
            row["Sentiment"],
            dtype=torch.long
        )

        return x, y