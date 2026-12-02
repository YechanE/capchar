# -*- coding: utf-8 -*-
"""초해상 모델 구조 (학습 코드 scripts/models.py 와 같은 정의 — 가중치 파일과 짝이 맞아야 함).

- ESPCN-EDSR  : 잔차 블록(EDSR, Lim 2017) + 서브픽셀 합성곱 업샘플(ESPCN, Shi 2016)
- TaxelFormer : 탁셀 16개 = 토큰인 트랜스포머 → PixelShuffle → 채널 주의 잔차 블록(RCAN)
입력 (B, 16) = ΔC / 1e4.  출력: depth (B, 8, 8) [mm], contact logit (B, 8, 8), tilt (B, 2; 쓰지 않음 — 한 프레임으로는 식별 불가).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def feat(x):
    """x: (B,16) [1e4 counts] → 동적 범위 압축 특징 (B,16,3)."""
    return torch.stack([x / 10.0, torch.sign(x) * torch.log1p(x.abs()), torch.sign(x) * torch.sqrt(x.abs() + 1e-6) / 3], -1)


class ResBlock(nn.Module):
    def __init__(self, c, ca=False):
        super().__init__()
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1))
        self.ca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c // 4, 1), nn.GELU(), nn.Conv2d(c // 4, c, 1),
                                nn.Sigmoid()) if ca else None

    def forward(self, x):
        y = self.b(x)
        if self.ca is not None:
            y = y * self.ca(y)
        return x + 0.5 * y


def coords(B, n, device):
    c = torch.linspace(-1, 1, n, device=device)
    V, U = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([U, V], 0)[None].expand(B, -1, -1, -1)


class ESPCN(nn.Module):
    def __init__(self, c=64, n_lr_blocks=4, n_hr_blocks=2, scale=2):
        super().__init__()
        self.inp = nn.Conv2d(3 + 2, c, 3, padding=1)
        self.lr = nn.Sequential(*[ResBlock(c) for _ in range(n_lr_blocks)])
        self.up = nn.Sequential(nn.Conv2d(c, c * scale * scale, 3, padding=1), nn.PixelShuffle(scale))
        self.hr = nn.Sequential(*[ResBlock(c) for _ in range(n_hr_blocks)])
        self.out = nn.Conv2d(c, 2, 3, padding=1)
        self.tilt = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 2))

    def forward(self, x):
        B = x.shape[0]
        f = feat(x).view(B, 4, 4, 3).permute(0, 3, 1, 2)
        h = self.lr(self.inp(torch.cat([f, coords(B, 4, x.device)], 1)))
        z = self.out(self.hr(self.up(h)))
        return F.softplus(z[:, 0]) * 0.5, z[:, 1], self.tilt(h) * 0.05


class TaxelFormer(nn.Module):
    def __init__(self, d=96, layers=4, heads=4, c=64, n_hr_blocks=3, scale=2, drop=0.1):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, 16, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.to_map = nn.Conv2d(d + 2, c * scale * scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)
        self.hr = nn.Sequential(*[ResBlock(c, ca=True) for _ in range(n_hr_blocks)])
        self.out = nn.Conv2d(c, 2, 3, padding=1)
        self.tilt = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))

    def forward(self, x):
        B = x.shape[0]
        t = self.norm(self.tf(self.emb(feat(x)) + self.pos))          # (B,16,d)
        m = t.transpose(1, 2).reshape(B, -1, 4, 4)
        h = self.shuffle(self.to_map(torch.cat([m, coords(B, 4, x.device)], 1)))
        z = self.out(self.hr(h))
        return F.softplus(z[:, 0]) * 0.5, z[:, 1], self.tilt(t.mean(1)) * 0.05


ARCH = {"espcn": ESPCN, "taxelformer": TaxelFormer}
