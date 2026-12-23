"""CRNN used by the OCR notebooks. One class serves the 32 px (v1) and 48 px (v2) checkpoints."""

from __future__ import annotations

import json

import torch
import torch.nn as nn
import torch.nn.functional as F


class CRNN(nn.Module):
    def __init__(self, num_classes: int, hidden_size: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(True),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),
            nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.MaxPool2d((2, 2), (2, 1), (0, 1)),
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0), nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.rnn = nn.LSTM(512, hidden_size, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # The CNN leaves 1 row at 32 px and 2 rows at 48 px; averaging handles both.
        conv = self.cnn(x).mean(dim=2).permute(0, 2, 1)
        rnn_out, _ = self.rnn(conv)
        output = F.log_softmax(self.fc(self.dropout(rnn_out)), dim=2)
        return output.permute(1, 0, 2)  # (T, B, classes)


def load_model(ckpt_path: str, vocab_path: str, device: str = "cpu"):
    """Return (model in eval mode, list of characters for class indices 1..n)."""
    with open(vocab_path, encoding="utf-8") as handle:
        chars = json.load(handle)
    model = CRNN(len(chars) + 1).to(device)  # +1 for the CTC blank at index 0
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    return model.eval(), chars
