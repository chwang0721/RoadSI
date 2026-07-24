"""Conditional velocity/noise backbone for temporal trajectory refinement."""

from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.VENets import get_timestep_embedding


class TimeResidualBlock(nn.Module):
    """Gated temporal residual block with a separate skip output."""

    def __init__(self, channel_size):
        super().__init__()
        self.conv1 = nn.Conv1d(channel_size, 2 * channel_size, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channel_size, 2 * channel_size, kernel_size=1)

    def forward(self, x, temb):
        """Transform ``x: [B, C, L]`` using a broadcast timestep embedding."""
        h = x + temb
        h = self.conv1(h)
        gate, filt = torch.chunk(h, 2, dim=1)
        h = torch.sigmoid(gate) * torch.tanh(filt)
        h = self.conv2(h)
        residual, skip = torch.chunk(h, 2, dim=1)
        return (x + residual) / sqrt(2.0), skip


class TimeNet(nn.Module):
    """Predict one temporal value per point conditioned on spatial features."""

    def __init__(self, channel_size, cond_dim, residual_num=2):
        super().__init__()
        self.ch = channel_size
        self.input_conv = nn.Conv1d(1 + cond_dim, channel_size, kernel_size=1)
        self.temb_proj = nn.Sequential(
            nn.Linear(channel_size, channel_size * 4),
            nn.SiLU(),
            nn.Linear(channel_size * 4, channel_size),
        )
        self.residual_layers = nn.ModuleList([TimeResidualBlock(channel_size) for _ in range(residual_num)])
        self.conv = nn.Conv1d(channel_size, channel_size, kernel_size=3, padding=1)
        self.output_conv = nn.Conv1d(channel_size, 1, kernel_size=3, padding=1)
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(self, y, t, cond):
        """Predict values shaped ``[B, L, 1]`` from time state and conditions.

        ``y`` is the current normalized log-pace state and ``cond`` contains the
        route-derived features for each trajectory position.
        """
        x = torch.cat((y, cond), dim=-1).permute(0, 2, 1)
        x = F.relu(self.input_conv(x))

        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb_proj(temb)[:, :, None]

        # Sum skip streams before the final prediction head.
        skip = None
        for layer in self.residual_layers:
            x, sk = layer(x, temb)
            skip = sk if skip is None else skip + sk
        x = skip / sqrt(len(self.residual_layers))
        x = F.relu(self.conv(x))
        x = self.output_conv(x)
        return x.permute(0, 2, 1)
