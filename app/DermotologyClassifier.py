"""Dermatoloji tabanlı çok sınıflı sınıflandırıcı ağı (34 girdi → 6 sınıf)."""

from torch import nn


class DermotologyClassifier(nn.Module):
    """Eğitim kodunuzdaki mimari ile aynı (34 özellik → 6 sınıf)."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(34, 98),
            nn.ReLU(),
            nn.Linear(98, 44),
            nn.ReLU(),
            nn.Linear(44, 22),
            nn.ReLU(),
            nn.Linear(22, 6),
        )

    def forward(self, x):
        return self.linear_layer_stack(x)
