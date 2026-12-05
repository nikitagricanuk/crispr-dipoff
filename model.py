"""Small, checkpoint-compatible version of the authors' LSTM."""
import numpy as np
import torch
from torch import nn


def get_device(name="auto"):
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    return torch.device(name)


def encode(guide, dna, ordered=False, mismatch=False):
    # Four-channel logical OR, or eight channels retaining which base is the guide.
    lookup = np.full(256, -1, dtype=np.int64)
    lookup[np.frombuffer(b"ATCG", dtype=np.uint8)] = np.arange(4)
    def one_hot(sequences):
        if any(len(s) != 23 for s in sequences):
            raise ValueError("Expected 23-base sequences including PAM")
        bases = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
        codes = lookup[bases].reshape(-1, 23)
        if (codes < 0).any():
            raise ValueError("Only A, T, C and G are supported")
        return np.eye(4, dtype=np.float32)[codes]
    a, b = one_hot(guide), one_hot(dna)
    result = np.concatenate((a, b), axis=-1) if ordered else np.maximum(a, b)
    if mismatch:
        flag = np.any(a != b, axis=-1, keepdims=True).astype(np.float32)
        result = np.concatenate((result, flag), axis=-1)
    return result


class RNN_Model_Generic(nn.Module):
    def __init__(self, emb_size=4, hidden_size=512, summary="last"):
        super().__init__()
        if summary not in ("last", "final", "attention"):
            raise ValueError("summary must be 'last', 'final' or 'attention'")
        self.summary = summary
        self.lstm = nn.LSTM(emb_size, hidden_size, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden_size * 2, 1, bias=False) if summary == "attention" else None
        start_size = hidden_size * 2
        self.hidden_layers = nn.ModuleList()
        for i in range(2):
            self.hidden_layers.append(nn.Sequential(
                nn.Linear(start_size, start_size // 2), nn.ReLU(), nn.Dropout(0.4)))
            start_size //= 2
        self.output = nn.Linear(start_size, 2)

    def forward(self, x):
        # PyTorch allocates zero states on x's device; no CPU allocation per batch.
        x, (hidden, cell) = self.lstm(x)
        if self.summary == "final":
            x = torch.cat((hidden[-2], hidden[-1]), dim=1)
        elif self.summary == "attention":
            weights = self.attention(x).softmax(dim=1)
            x = (weights * x).sum(dim=1)
        else:
            x = x[:, -1, :]
        for layer in self.hidden_layers:
            x = layer(x)
        return self.output(x)  # CrossEntropyLoss expects logits, not probabilities.


@torch.inference_mode()
def predict(model, x, batch_size=2048):
    model.eval()
    result = [model(batch).softmax(1)[:, 1].cpu().numpy()
              for batch in x.split(batch_size)]
    return np.concatenate(result)
