from __future__ import annotations

import json
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import nn


# New - 2026-11-21: every match is normalized by the mean and spread of the matches of its pair, which is how it sees the others;
# x (B, M, C) is zero on padded matches, m (B, M, 1) marks the real ones, n (B, 1, 1) counts them
def context_norm(x: torch.Tensor, m: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    mean = x.sum(1, keepdim=True) / n
    var = (x * x).sum(1, keepdim=True) / n - mean * mean
    return (x - mean) * torch.rsqrt(var.clamp_min(0.0) + 1e-5) * m


class ContextBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(width, width), nn.Linear(width, width)

    def forward(self, x: torch.Tensor, m: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        h = self.fc2(torch.relu(self.fc1(torch.relu(context_norm(x, m, n)))))
        return (x + h) * m


# New - 2026-11-21: a network over the set of matches of a pair; the order of the matches does not matter
class MatchSetNet(nn.Module):
    def __init__(self, n_features: int, width: int, blocks: int):
        super().__init__()
        self.n_features, self.width, self.n_blocks = n_features, width, blocks
        self.embed = nn.Linear(n_features, width)
        self.blocks = nn.ModuleList([ContextBlock(width) for _ in range(blocks)])
        # the heads read normalized features, so their outputs do not run off with the size of the features
        self.norm, self.pool_norm = nn.LayerNorm(width), nn.LayerNorm(2 * width)
        print(json.dumps({"net": "match_set", "n_features": n_features, "width": width, "blocks": blocks,
                          "parameters": sum(p.numel() for p in self.parameters())}), flush=True)

    def forward(self, f: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        assert f.ndim == 3 and f.shape[-1] == self.n_features and mask.shape == f.shape[:2], (tuple(f.shape), tuple(mask.shape))
        m = mask[..., None].to(f.dtype)
        n = m.sum(1, keepdim=True).clamp_min(1)
        x = self.embed(f) * m
        for block in self.blocks:
            x = block(x, m, n)
        mean = x.sum(1) / n[:, 0]
        top = torch.where(mask[..., None], x, torch.full_like(x, -1e4)).max(1).values
        top = torch.where(mask.any(1)[:, None], top, torch.zeros_like(top))
        # per match (B, M, width), and the pair as a whole (B, 2 width)
        return self.norm(x) * m, self.pool_norm(torch.cat([mean, top], -1))


def _conv(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.ReLU())


# New - 2026-11-21: three resolutions with skips; the coarsest level also sees its own mean, so one view-wide offset is expressible
class DepthUNet(nn.Module):
    def __init__(self, in_channels: int, channels: List[int]):
        super().__init__()
        assert len(channels) == 3 and all(c % 8 == 0 for c in channels), f"channels {channels}: three multiples of 8"
        self.in_channels, self.channels = in_channels, list(channels)
        c1, c2, c3 = channels
        self.enc1 = nn.Sequential(_conv(in_channels, c1), _conv(c1, c1))
        self.enc2 = nn.Sequential(_conv(c1, c2), _conv(c2, c2))
        self.enc3 = nn.Sequential(_conv(c2, c3), _conv(c3, c3))
        self.context = nn.Sequential(nn.Linear(c3, c3), nn.ReLU())
        self.dec2 = nn.Sequential(_conv(2 * c3 + c2, c2), _conv(c2, c2))
        self.dec1 = nn.Sequential(_conv(c2 + c1, c1), _conv(c1, c1))
        self.head = nn.Conv2d(c1, 1, 1)
        # the correction starts at zero
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        print(json.dumps({"net": "depth_unet", "in_channels": in_channels, "channels": self.channels,
                          "parameters": sum(p.numel() for p in self.parameters())}), flush=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4 and x.shape[1] == self.in_channels and x.shape[2] % 4 == 0 and x.shape[3] % 4 == 0, tuple(x.shape)
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        g = self.context(e3.mean((2, 3)))[:, :, None, None].expand_as(e3)
        up = F.interpolate(torch.cat([e3, g], 1), size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([up, e2], 1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], 1))
        return self.head(d1)[:, 0]
