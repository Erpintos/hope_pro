# cnn/models.py
import torch
import torch.nn as nn


class TinyShockCNN(nn.Module):
    """
    CNN 1D ligera para clasificación Shock / No-Shock
    Entrada esperada: (B, 1, L) con L ~ 2000 (8 s a 250 Hz).
    Gracias al AdaptiveAvgPool1d, L no necesita ser exacto.
    """

    def __init__(self, input_channels: int = 1):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv1d(input_channels, 16, kernel_size=15, padding=7, stride=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),  # reducción total x4
        )

        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),  # reducción total x8
        )

        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            # sin pool final → dejamos algo de estructura temporal
        )

        # Global Average Pooling → (B, 64, L) → (B, 64, 1)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (B, 1, L)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.global_pool(x).squeeze(-1)  # (B, 64)
        logits = self.fc(x)                  # (B, 1)
        return logits  # usar con BCEWithLogitsLoss

    def predict_proba(self, x):
        """
        Modo inferencia: devuelve probabilidad en [0,1].
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
        return probs