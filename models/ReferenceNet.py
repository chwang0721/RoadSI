"""One-dimensional conditional U-Net used by the reference diffusion model."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.VENets import get_timestep_embedding


class Upsample(nn.Module):
    """Double sequence length with nearest-neighbor interpolation and a convolution."""

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        """Upsample ``x`` from ``[B, C, L]`` to ``[B, C, 2L]``."""
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        x = self.conv(x)
        return x


class Downsample(nn.Module):
    """Halve sequence length with explicit padding and a strided convolution."""

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x):
        """Downsample a channel-first sequence tensor."""
        pad = (1, 1)
        x = F.pad(x, pad, mode="constant", value=0)
        x = self.conv(x)
        return x


class ResnetBlock(nn.Module):
    """Residual convolution block conditioned on a diffusion-time embedding."""

    def __init__(self, in_channels, out_channels, dropout, num_groups, temb_channels):
        super().__init__()

        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)

        self.temb_proj = nn.Linear(temb_channels, out_channels)

        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

        self.activation = nn.SiLU()
        self.res_conv = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x, temb):
        """Transform ``x: [B, C, L]`` using ``temb: [B, D]``."""
        h = self.norm1(x)
        h = self.activation(h)
        h = self.conv1(h)

        h = h + self.temb_proj(self.activation(temb)).unsqueeze(-1)

        h = self.norm2(h)
        h = self.activation(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return self.res_conv(x) + h


class AttBlock(nn.Module):
    """Apply self-attention over trajectory positions with a residual connection."""

    def __init__(self, in_channels, num_groups):
        super().__init__()

        self.norm = nn.GroupNorm(num_groups, in_channels)
        self.q = nn.Conv1d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = nn.Conv1d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = nn.Conv1d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.proj_out = nn.Conv1d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        """Apply attention to ``x: [B, C, L]`` without changing its shape."""
        h = self.norm(x)

        q = self.q(h)
        k = self.k(h)
        v = self.v(h)

        B, C, L = q.shape
        attn_logits = q.transpose(-2, -1) @ k
        attn_logits = attn_logits * (C ** -0.5)
        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_out = attn_weights @ v.transpose(-2, -1)
        attn_out = attn_out.transpose(-2, -1)

        out = self.proj_out(attn_out)
        return x + out


class Model(nn.Module):
    """Predict diffusion noise with a compact sequence U-Net.

    Public inputs and outputs use ``[batch, length, channels]`` layout; internal
    convolutions use the channel-first ``[batch, channels, length]`` layout.
    """

    def __init__(self, channel_size, in_channels, dropout=0.1, num_groups=32):
        super().__init__()
        ch, out_ch, ch_mult = channel_size, in_channels, (1, 2, 2)

        self.ch = ch
        self.temb_ch = ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = 1

        self.temb = nn.Sequential(
            nn.Linear(ch, self.temb_ch),
            nn.SiLU(),
            nn.Linear(self.temb_ch, self.temb_ch),
        )

        self.conv_in = nn.Conv1d(in_channels, ch, kernel_size=3, stride=1, padding=1)
        nn.init.kaiming_normal_(self.conv_in.weight)

        # Encoder feature maps are retained for U-Net skip connections.
        self.down = nn.ModuleList()
        in_ch_mult = (1,) + ch_mult
        block_in = None
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(ResnetBlock(block_in, block_out, dropout, num_groups, self.temb_ch))
                block_in = block_out
            down = nn.Module()
            down.block = block
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in)
            self.down.append(down)

        self.attn = AttBlock(block_in, num_groups)

        # Decoder blocks consume the matching encoder features in reverse order.
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(ResnetBlock(block_in + skip_in, block_out, dropout, num_groups, self.temb_ch))
                block_in = block_out
            up = nn.Module()
            up.block = block
            if i_level != 0:
                up.upsample = Upsample(block_in)
            self.up.insert(0, up)

        self.norm_out = nn.GroupNorm(num_groups, block_in)
        self.activation = nn.SiLU()
        self.conv_out = nn.Conv1d(block_in, out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, x, t, sd_embed):
        """Predict noise for trajectories ``x`` at diffusion indices ``t``."""
        x = x.permute(0, 2, 1)
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb(temb) + sd_embed

        hs = [self.conv_in(x)]

        for i_level in range(self.num_resolutions):
            for block in self.down[i_level].block:
                hs.append(block(hs[-1], temb))
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        h = self.attn(hs[-1])

        for i_level in reversed(range(self.num_resolutions)):
            for block in self.up[i_level].block:
                skip = hs.pop()
                if h.size(-1) != skip.size(-1):
                    h = F.pad(h, (0, skip.size(-1) - h.size(-1)))
                h = block(torch.cat([h, skip], dim=1), temb)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        h = self.activation(self.norm_out(h))
        h = self.conv_out(h)
        return h.permute(0, 2, 1)


class RefModel(nn.Module):
    """Condition the reference U-Net on normalized origin/destination coordinates."""

    def __init__(self, channel_size, condition_dim=4):
        super(RefModel, self).__init__()
        self.model = Model(channel_size, in_channels=2)
        self.linear = nn.Linear(condition_dim, channel_size * 4)

    def forward(self, x, t, sd):
        """Predict noise for ``x: [B, L, 2]`` using ``sd: [B, 4]``."""
        sd_emb = self.linear(sd)
        pred_noise = self.model(x, t, sd_emb)
        return pred_noise
