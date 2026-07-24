"""Velocity and noise networks for the spatial stochastic interpolant."""

import math
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_timestep_embedding(timesteps, embedding_dim):
    """Create sinusoidal embeddings for a batch of continuous timesteps."""
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    emb = emb.to(device=timesteps.device)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    return emb


class CrossAttention(nn.Module):
    """Single-head scaled dot-product attention with learned projections."""

    def __init__(self, d_model):
        super().__init__()
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.scale = d_model ** -0.5

    def forward(self, q, k, v):
        """Attend from query positions to road-attribute positions."""
        q = self.query_proj(q)
        k = self.key_proj(k)
        v = self.value_proj(v)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        return attn @ v


class ResidualBlock(nn.Module):
    """Gated residual block that returns residual and skip streams."""

    def __init__(self, channel_size):
        super().__init__()
        self.conv1 = nn.Conv1d(channel_size, 2 * channel_size, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(channel_size, 2 * channel_size, kernel_size=1, stride=1, padding=0)

    def forward(self, x, temb):
        """Transform channel-first features conditioned on timestep embedding."""
        h = x + temb
        h = self.conv1(h)

        gate, filter = torch.chunk(h, 2, dim=1)
        h = torch.sigmoid(gate) * torch.tanh(filter)

        h = self.conv2(h)
        residual, skip = torch.chunk(h, 2, dim=1)
        return (x + residual) / sqrt(2.0), skip


class RoadAwareResidualBlock(nn.Module):
    """Gated residual block with cross-attention to projected road geometry."""

    def __init__(self, channel_size):
        super().__init__()
        self.conv1 = nn.Conv1d(channel_size, 2 * channel_size, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(channel_size, 2 * channel_size, kernel_size=1, stride=1, padding=0)
        self.cross_attn = CrossAttention(channel_size * 2)

    def forward(self, x, temb, road_attr):
        """Fuse ``x: [B, C, L]`` with ``road_attr: [B, L, 2C]``."""
        h = x + temb
        h = self.conv1(h)

        q = h.permute(0, 2, 1)
        k = road_attr
        v = road_attr
        attn_out = self.cross_attn(q, k, v)
        h = q + attn_out
        h = h.permute(0, 2, 1)

        gate, filter = torch.chunk(h, 2, dim=1)
        h = torch.sigmoid(gate) * torch.tanh(filter)

        h = self.conv2(h)
        residual, skip = torch.chunk(h, 2, dim=1)
        return (x + residual) / sqrt(2.0), skip


class VNet(nn.Module):
    """Estimate the spatial interpolation velocity conditioned on nearby roads."""

    def __init__(self, channel_size, road_dim=2, residual_num=5):
        super().__init__()
        self.ch = channel_size

        self.input_conv = nn.Conv1d(2, channel_size, kernel_size=1, stride=1, padding=0)
        self.road_proj = nn.Linear(road_dim, channel_size * 2)
        self.temb_proj = nn.Sequential(
            nn.Linear(channel_size, channel_size * 4),
            nn.SiLU(),
            nn.Linear(channel_size * 4, channel_size),
        )
        self.residual_layers = nn.ModuleList([RoadAwareResidualBlock(channel_size) for _ in range(residual_num)])
        self.conv = nn.Conv1d(channel_size, channel_size, kernel_size=3, stride=1, padding=1)
        self.output_conv = nn.Conv1d(channel_size, 2, kernel_size=3, stride=1, padding=1)
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(self, x, t, road_attr):
        """Predict velocity for ``x: [B, L, 2]`` and road projections."""
        x = x.permute(0, 2, 1)
        x = F.relu(self.input_conv(x))

        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb_proj(temb)[:, :, None]
        road_attr = self.road_proj(road_attr)

        # Aggregate skip streams from all residual blocks, as in WaveNet.
        skip = None
        for layer in self.residual_layers:
            x, sk = layer(x, temb, road_attr)
            skip = sk if skip is None else skip + sk
        x = skip / sqrt(len(self.residual_layers))
        x = F.relu(self.conv(x))
        x = self.output_conv(x)
        return x.permute(0, 2, 1)


class ENet(nn.Module):
    """Estimate the Gaussian interpolation noise without road conditioning."""

    def __init__(self, channel_size, residual_num=5):
        super().__init__()
        self.ch = channel_size

        self.input_conv = nn.Conv1d(2, channel_size, kernel_size=1, stride=1, padding=0)
        self.temb_proj = nn.Sequential(
            nn.Linear(channel_size, channel_size * 4),
            nn.SiLU(),
            nn.Linear(channel_size * 4, channel_size),
        )
        self.residual_layers = nn.ModuleList([ResidualBlock(channel_size) for _ in range(residual_num)])
        self.conv = nn.Conv1d(channel_size, channel_size, kernel_size=3, stride=1, padding=1)
        self.output_conv = nn.Conv1d(channel_size, 2, kernel_size=3, stride=1, padding=1)
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(self, x, t):
        """Predict noise for spatial states ``x: [B, L, 2]``."""
        x = x.permute(0, 2, 1)
        x = F.relu(self.input_conv(x))

        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb_proj(temb)[:, :, None]

        skip = None
        for layer in self.residual_layers:
            x, sk = layer(x, temb)
            skip = sk if skip is None else skip + sk
        x = skip / sqrt(len(self.residual_layers))
        x = F.relu(self.conv(x))
        x = self.output_conv(x)
        return x.permute(0, 2, 1)
