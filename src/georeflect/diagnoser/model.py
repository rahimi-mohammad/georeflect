from __future__ import annotations

import json
from typing import List

import torch
from torch import nn

from georeflect.registry import Registry

MODELS: Registry = Registry("diagnoser model")


# New - 2026-11-10
@MODELS.register("mlp")
class DiagnoserMLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden: List[int], dropout: float):
        super().__init__()
        self.n_features, self.n_classes, self.hidden, self.dropout = n_features, n_classes, list(hidden), dropout
        layers, width = [], n_features
        for h in self.hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        self.net = nn.Sequential(*layers, nn.Linear(width, n_classes))
        print(json.dumps({"model": "mlp", "n_features": n_features, "n_classes": n_classes, "hidden": self.hidden,
                          "dropout": dropout, "parameters": sum(p.numel() for p in self.parameters())}), flush=True)

    def init_args(self) -> dict:
        return {"n_features": self.n_features, "n_classes": self.n_classes, "hidden": self.hidden, "dropout": self.dropout}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 2 and x.shape[1] == self.n_features, (tuple(x.shape), self.n_features)
        return self.net(x)


# New - 2026-11-10
@MODELS.register("pair_cnn")
class PairCNN(nn.Module):
    def __init__(self, in_channels: int, n_scalars: int, n_classes: int, channels: List[int], embed: int,
                 head_hidden: int, dropout: float):
        super().__init__()
        self.in_channels, self.n_scalars, self.n_classes = in_channels, n_scalars, n_classes
        self.channels, self.embed, self.head_hidden, self.dropout = list(channels), embed, head_hidden, dropout
        layers, width = [], in_channels
        for c in self.channels:
            layers += [nn.Conv2d(width, c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            width = c
        # one encoder shared by both views of the pair
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, embed), nn.ReLU())
        self.scalar_net = nn.Sequential(nn.Linear(n_scalars, embed), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(3 * embed, head_hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(head_hidden, n_classes))
        print(json.dumps({"model": "pair_cnn", **self.init_args(),
                          "parameters": sum(p.numel() for p in self.parameters())}), flush=True)

    def init_args(self) -> dict:
        return {"in_channels": self.in_channels, "n_scalars": self.n_scalars, "n_classes": self.n_classes,
                "channels": self.channels, "embed": self.embed, "head_hidden": self.head_hidden, "dropout": self.dropout}

    def forward(self, maps: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        assert maps.ndim == 5 and maps.shape[1] == 2 and maps.shape[2] == self.in_channels, tuple(maps.shape)
        assert scalars.shape == (maps.shape[0], self.n_scalars), (tuple(scalars.shape), self.n_scalars)
        B = maps.shape[0]
        f = self.encoder(maps.flatten(0, 1)).view(B, 2, -1)
        z = torch.cat([f[:, 0] + f[:, 1], (f[:, 0] - f[:, 1]).abs(), self.scalar_net(scalars)], 1)
        return self.head(z)
