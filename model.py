import torch.nn as nn


class LPDiagnosisMLP(nn.Module):
    def __init__(self, n_grid=240, n_channels=2, hidden=40, n_classes=3):
        super().__init__()
        self.n_grid = n_grid
        self.n_channels = n_channels
        in_dim = n_grid * n_channels
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden // 2, n_classes),
        )

    def forward(self, x):
        return self.net(x.flatten(1))
