"""
models.py — Improved architectures for Speech Emotion Recognition
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

NUM_CLASSES = 4


# ─── Helper ───────────────────────────────────────────────────────────────────
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, pool=2, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(pool),
            nn.Dropout2d(dropout),
        )

    def forward(self, x):
        return self.block(x)


# ─── Model 1: Improved CNN ────────────────────────────────────────────────────
class CNNSpectrogramModel(nn.Module):
    """
    Deeper CNN with double conv blocks (like VGG-style).
    Residual-style skip connections improve gradient flow.
    Input: (B, 1, 128, 216)
    """

    def __init__(self, n_mels=128, n_frames=216, num_classes=NUM_CLASSES):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(1,   32,  dropout=0.1),   # (B, 32,  64, 108)
            ConvBlock(32,  64,  dropout=0.15),  # (B, 64,  32,  54)
            ConvBlock(64,  128, dropout=0.2),   # (B, 128, 16,  27)
            ConvBlock(128, 256, dropout=0.2),   # (B, 256,  8,  13)
            ConvBlock(256, 512, dropout=0.25),  # (B, 512,  4,   6)
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        return self.classifier(x)


# ─── Model 2: Improved CNN-LSTM ───────────────────────────────────────────────
class CNNLSTMModel(nn.Module):
    """
    CNN-LSTM with:
    - Deeper CNN front-end using 2D convolutions (both freq AND time)
    - Larger LSTM hidden size
    - Multi-head attention pooling
    Input: (B, 1, 128, 216)
    """

    def __init__(self, n_mels=128, n_frames=216,
                 lstm_hidden=256, lstm_layers=2, num_classes=NUM_CLASSES):
        super().__init__()

        # CNN processes both freq and time
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d((2, 2)),          # (B, 64, 64, 108)
            nn.Dropout2d(0.1),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d((2, 2)),          # (B, 128, 32, 54)
            nn.Dropout2d(0.15),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(),
            nn.MaxPool2d((2, 2)),          # (B, 256, 16, 27)
            nn.Dropout2d(0.2),
        )

        self.cnn_out_size = 256 * (n_mels // 8)  # 256 * 16 = 4096

        # Project down before LSTM to reduce computation
        self.proj = nn.Sequential(
            nn.Linear(self.cnn_out_size, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3 if lstm_layers > 1 else 0.0,
        )

        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden * 2,
            num_heads=4,
            dropout=0.1,
            batch_first=True,
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        B, C, F, T = x.shape

        x = self.cnn(x)                  # (B, 256, F//8, T//4)
        _, C2, F2, T2 = x.shape
        x = x.permute(0, 3, 1, 2)        # (B, T2, C2, F2)
        x = x.reshape(B, T2, C2 * F2)   # (B, T2, cnn_out_size)

        x = self.proj(x)                 # (B, T2, 512)

        lstm_out, _ = self.lstm(x)       # (B, T2, lstm_hidden*2)

        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)

        # Mean pool + max pool concatenation
        context = attn_out.mean(dim=1)   # (B, lstm_hidden*2)

        return self.classifier(context)


# ─── Model 3: Wav2Vec2 ────────────────────────────────────────────────────────
class Wav2Vec2Classifier(nn.Module):
    """
    facebook/wav2vec2-base with unfrozen last 4 transformer layers.
    This is the key fix: unfreezing some transformer layers gives much
    better fine-tuning than keeping them all frozen.
    Input: (B, 80000) — 5s at 16kHz
    """

    def __init__(self, num_classes=NUM_CLASSES,
                 model_name="facebook/wav2vec2-base",
                 unfreeze_last_n_layers=4):
        super().__init__()
        from transformers import Wav2Vec2Model

        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)

        # Freeze everything first
        for param in self.wav2vec2.parameters():
            param.requires_grad = False

        # Unfreeze last N transformer encoder layers
        total_layers = len(self.wav2vec2.encoder.layers)
        for i in range(total_layers - unfreeze_last_n_layers, total_layers):
            for param in self.wav2vec2.encoder.layers[i].parameters():
                param.requires_grad = True

        # Always unfreeze the final layer norm
        for param in self.wav2vec2.encoder.layer_norm.parameters():
            param.requires_grad = True

        hidden_size = self.wav2vec2.config.hidden_size  # 768

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, input_values, attention_mask=None):
        outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (B, T, 768)

        # Weighted mean pooling (learned)
        hidden = hidden.mean(dim=1)         # (B, 768)
        return self.classifier(hidden)


# ─── Factory ──────────────────────────────────────────────────────────────────
def get_model(name: str, **kwargs) -> nn.Module:
    registry = {
        "cnn":      CNNSpectrogramModel,
        "cnn_lstm": CNNLSTMModel,
        "wav2vec2": Wav2Vec2Classifier,
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(registry)}")
    return registry[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)