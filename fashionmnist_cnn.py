"""CNN velocity model for the FashionMNIST Diag-CFM example."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from fashionmnist_stats import IMAGE_SHAPE, NUM_LABELS, NUM_PIXELS


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal embedding for scalar flow time."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half_dim, device=t.device, dtype=t.dtype)
            / half_dim
        )
        angles = t * frequencies.unsqueeze(0)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ConvResBlock(nn.Module):
    """Residual convolution block with FiLM conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        downsample: bool = False,
    ) -> None:
        super().__init__()
        stride = 2 if downsample else 1
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.norm1 = nn.GroupNorm(min(8, out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, out_channels), out_channels)
        self.cond_proj = nn.Linear(cond_dim, 2 * out_channels)
        self.skip = (
            nn.Conv2d(in_channels, out_channels, 1, stride=stride)
            if in_channels != out_channels or downsample
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        scale, shift = self.cond_proj(cond).chunk(2, dim=1)
        h = h * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.norm2(self.conv2(h))
        return F.silu(h + self.skip(x))


class SelfAttention2d(nn.Module):
    """Self-attention over a small 2D feature map."""

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        h = self.norm(x)
        tokens = h.view(batch_size, channels, height * width).permute(0, 2, 1)
        attended, _ = self.attn(tokens, tokens, tokens)
        attended = attended.permute(0, 2, 1).view(batch_size, channels, height, width)
        return x + attended


class FashionMNISTCNNVelocity(nn.Module):
    """U-Net style velocity field for FashionMNIST Diag-CFM.

    The public Diag-CFM convention is:
        input:  [image_state, label_state, t]
        output: [image_velocity, label_velocity]
    """

    def __init__(
        self,
        base_channels: int = 64,
        time_emb_dim: int = 64,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        image_channels, _, _ = IMAGE_SHAPE
        channels = [base_channels, 2 * base_channels, 4 * base_channels]
        cond_dim = channels[2]

        self.time_emb = SinusoidalTimeEmbedding(time_emb_dim)
        self.cond_mlp = nn.Sequential(
            nn.Linear(NUM_LABELS + time_emb_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        self.enc1 = ConvResBlock(image_channels, channels[0], cond_dim)
        self.enc2 = ConvResBlock(channels[0], channels[1], cond_dim, downsample=True)
        self.enc3 = ConvResBlock(channels[1], channels[2], cond_dim, downsample=True)
        self.enc3_attn = SelfAttention2d(channels[2]) if use_attention else None

        self.bottleneck = ConvResBlock(channels[2], channels[2], cond_dim)
        self.bottleneck_attn = SelfAttention2d(channels[2]) if use_attention else None

        self.dec3 = ConvResBlock(channels[2] + channels[1], channels[1], cond_dim)
        self.dec2 = ConvResBlock(channels[1] + channels[0], channels[0], cond_dim)
        self.image_head = nn.Conv2d(channels[0], image_channels, 3, padding=1)

        self.label_head = nn.Sequential(
            nn.Linear(channels[2] + cond_dim, channels[1]),
            nn.SiLU(),
            nn.Linear(channels[1], NUM_LABELS),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        image_state = inputs[:, :NUM_PIXELS]
        label_state = inputs[:, NUM_PIXELS : NUM_PIXELS + NUM_LABELS]
        time = inputs[:, -1:]

        cond = self.cond_mlp(torch.cat([label_state, self.time_emb(time)], dim=1))
        image = image_state.view(inputs.shape[0], *IMAGE_SHAPE)

        enc1 = self.enc1(image, cond)
        enc2 = self.enc2(enc1, cond)
        enc3 = self.enc3(enc2, cond)
        if self.enc3_attn is not None:
            enc3 = self.enc3_attn(enc3)

        h = self.bottleneck(enc3, cond)
        if self.bottleneck_attn is not None:
            h = self.bottleneck_attn(h)

        pooled = h.mean(dim=(2, 3))
        label_velocity = self.label_head(torch.cat([pooled, cond], dim=1))

        h = F.interpolate(h, size=enc2.shape[2:], mode="nearest")
        h = self.dec3(torch.cat([h, enc2], dim=1), cond)
        h = F.interpolate(h, size=enc1.shape[2:], mode="nearest")
        h = self.dec2(torch.cat([h, enc1], dim=1), cond)
        image_velocity = self.image_head(h).view(inputs.shape[0], -1)

        return torch.cat([image_velocity, label_velocity], dim=1)
