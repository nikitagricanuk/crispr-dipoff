"""Independent implementation of the CNN–BiLSTM–attention–focal recipe."""
import numpy as np
import torch
from torch import nn
from model import encode


def bundle_features(guide, dna):
    # Preserve the original OR channels and make three existing cues explicit.
    union = encode(guide, dna)
    mismatch = (union.sum(axis=2, keepdims=True) == 2).astype(np.float32)
    length = union.shape[1]
    pam = np.broadcast_to((np.arange(length) >= length - 3)[None, :, None],
                          (len(guide), length, 1)).astype(np.float32)
    position = np.broadcast_to(np.linspace(0, 1, length, dtype=np.float32)[None, :, None],
                               (len(guide), length, 1))
    return np.concatenate((union, mismatch, pam, position), axis=2)


class AttentionFocalBundle(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(7, 32, 3, padding=1),
                                  nn.BatchNorm1d(32), nn.ReLU())
        self.lstm = nn.LSTM(32, 64, batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(nn.Linear(128, 64), nn.Tanh(),
                                       nn.Linear(64, 1, bias=False))
        self.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(128, 64), nn.ReLU(),
                                        nn.Dropout(.2), nn.Linear(64, 1))

    def forward(self, x):
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        x, _ = self.lstm(x)
        weights = self.attention(x).softmax(dim=1)
        context = (weights * x).sum(dim=1)
        return self.classifier(context).squeeze(-1)


def focal_loss(logits, targets, gamma=2., alpha=.75):
    ce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probability = logits.sigmoid()
    pt = targets * probability + (1 - targets) * (1 - probability)
    weight = targets * alpha + (1 - targets) * (1 - alpha)
    return (weight * (1 - pt).pow(gamma) * ce).mean()


@torch.inference_mode()
def predict_scores(model, x, batch_size=2048):
    model.eval()
    result = []
    for batch in x.split(batch_size):
        logits = model(batch)
        probability = logits.sigmoid() if logits.ndim == 1 else logits.softmax(1)[:, 1]
        result.append(probability.cpu().numpy())
    return np.concatenate(result)
