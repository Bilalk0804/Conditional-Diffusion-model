import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Standard sinusoidal embedding for diffusion timestep t.
    """
    half = dim // 2
    device = timesteps.device
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=device) / max(half - 1, 1))
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, t_emb_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.t_proj = nn.Linear(t_emb_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        # Inject timestep context as feature-wise bias.
        h = h + self.t_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, t_emb_dim: int):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, t_emb_dim)
        self.down = nn.Conv2d(out_ch, out_ch, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.res(x, t_emb)
        d = self.down(h)
        return h, d


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, t_emb_dim: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.res = ResBlock(out_ch + skip_ch, out_ch, t_emb_dim)

    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Handle odd sizes robustly.
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.res(x, t_emb)


class ConditionalUNet(nn.Module):
    """
    DDPM epsilon-network for channel estimation.

    Input channels:
      - H_t (2): noisy channel (real/imag)
      - Y_interp (2): dense interpolated pilot observation (real/imag)
      - pilot_mask (1): pilot locations
    Total input channels = 5, output channels = 2 (predicted noise on H_t).
    """

    def __init__(self, base_ch: int = 64, t_emb_dim: int = 128, in_ch: int = 5, out_ch: int = 2):
        super().__init__()
        self.t_mlp = nn.Sequential(
            nn.Linear(t_emb_dim, t_emb_dim * 2),
            nn.SiLU(),
            nn.Linear(t_emb_dim * 2, t_emb_dim),
        )

        self.in_conv = nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1)

        self.down1 = DownBlock(base_ch, base_ch * 2, t_emb_dim)
        self.down2 = DownBlock(base_ch * 2, base_ch * 4, t_emb_dim)

        self.mid1 = ResBlock(base_ch * 4, base_ch * 4, t_emb_dim)
        self.mid2 = ResBlock(base_ch * 4, base_ch * 4, t_emb_dim)

        self.up2 = UpBlock(base_ch * 4, base_ch * 4, base_ch * 2, t_emb_dim)
        self.up1 = UpBlock(base_ch * 2, base_ch * 2, base_ch, t_emb_dim)

        self.out_norm = nn.GroupNorm(8, base_ch)
        self.out_conv = nn.Conv2d(base_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, h_noisy: torch.Tensor, t: torch.Tensor, y_interp: torch.Tensor, pilot_mask: torch.Tensor) -> torch.Tensor:
        # Concatenate condition channels with noisy channel state.
        x = torch.cat([h_noisy, y_interp, pilot_mask], dim=1)
        t_emb = sinusoidal_timestep_embedding(t, self.t_mlp[0].in_features)
        t_emb = self.t_mlp(t_emb)

        x0 = self.in_conv(x)
        s1, d1 = self.down1(x0, t_emb)
        s2, d2 = self.down2(d1, t_emb)

        m = self.mid1(d2, t_emb)
        m = self.mid2(m, t_emb)

        u2 = self.up2(m, s2, t_emb)
        u1 = self.up1(u2, s1, t_emb)

        out = self.out_conv(F.silu(self.out_norm(u1)))
        return out

