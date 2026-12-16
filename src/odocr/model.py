"""Small variable-width CRNN for odometer text crops; independent of production OCR."""
from __future__ import annotations

import torch
from torch import nn


class OdometerCRNN(nn.Module):
    def __init__(self, vocab: str = "0123456789.", hidden_size: int = 128):
        super().__init__()
        self.vocab = vocab
        self.blank_index = len(vocab)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),
        )
        self.sequence = nn.LSTM(128, hidden_size, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(hidden_size * 2, len(vocab) + 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # Input Bx1x32xW; output log probabilities TxBx(vocab+CTC blank).
        features = self.encoder(images).squeeze(2).transpose(1, 2)
        features, _ = self.sequence(features)
        return self.classifier(features).log_softmax(dim=-1).transpose(0, 1)

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        # Two 2x2 max-pool operations.
        return torch.div(widths, 4, rounding_mode="floor")


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor, vocab: str) -> list[str]:
    blank = len(vocab)
    outputs: list[str] = []
    ids = log_probs.argmax(dim=-1).transpose(0, 1).detach().cpu()
    for row, length in zip(ids, lengths.detach().cpu().tolist()):
        chars: list[str] = []
        previous = None
        for index in row[:length].tolist():
            if index != previous and index != blank:
                chars.append(vocab[index])
            previous = index
        outputs.append("".join(chars))
    return outputs
