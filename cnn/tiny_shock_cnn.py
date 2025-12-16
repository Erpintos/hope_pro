# cnn/tiny_shock_cnn.py
import torch
import torch.nn as nn


class TinyShockCNN(nn.Module):
    """
    CNN 1D compacta para clasificar ventanas de ECG (SHOCK / NO_SHOCK).

    Entrada esperada: (B, 1, L) con L ≈ 2000 muestras (8 s a 250 Hz),
    pero gracias a AdaptiveAvgPool1d no dependemos del L exacto.
    """

    def __init__(self, input_channels: int = 1):
        super().__init__()

        # Bloque 1: reduce fuerte la dimensión temporal
        self.conv1 = nn.Sequential(
            nn.Conv1d(input_channels, 16, kernel_size=15, padding=7, stride=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),  # reducción total x4
        )

        # Bloque 2: más abstracción
        self.conv2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),  # reducción total x8
        )

        # Bloque 3: profundidad extra sin más pooling
        self.conv3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )

        # Global Average Pooling: (B, 64, L') -> (B, 64)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Cabeza densa mínima (pocos parámetros → menos overfitting)
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(64, 1),  # salida: logit (NO hay sigmoid aquí)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: tensor (B, 1, L)
        devuelve logits (B, 1)
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        x = self.global_pool(x).squeeze(-1)  # (B, 64)
        logits = self.fc(x)                  # (B, 1)
        return logits  # sigmoid se aplica fuera (en la loss o en inferencia)