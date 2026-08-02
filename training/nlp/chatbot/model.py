import torch
import torch.nn as nn


class ChatbotClassifier(nn.Module):

    def __init__(
        self,
        vocab_size,
        num_classes,
        embedding_dim=128
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.network = nn.Sequential(

            nn.Linear(
                embedding_dim,
                128
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(
                64,
                num_classes
            )

        )

    def forward(self, x):

        x = self.embedding(x)

        x = x.mean(dim=1)

        return self.network(x)