import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class DiffusionConfig:
    n_timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    schedule: str = "linear"  # "linear" or "cosine"


class DDPMScheduler:
    """
    Forward diffusion scheduler for channel tensors H shaped [B, 2, K, M].

    In channel estimation, H is the latent clean channel grid and q(H_t|H_0)
    progressively perturbs it with Gaussian noise during training.
    """

    def __init__(self, cfg: DiffusionConfig, device: Optional[torch.device] = None):
        self.cfg = cfg
        self.device = device if device is not None else torch.device("cpu")
        self.betas = self._build_beta_schedule(cfg).to(self.device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

    def _build_beta_schedule(self, cfg: DiffusionConfig) -> torch.Tensor:
        if cfg.schedule == "linear":
            return torch.linspace(cfg.beta_start, cfg.beta_end, cfg.n_timesteps, dtype=torch.float32)

        if cfg.schedule == "cosine":
            # Nichol & Dhariwal cosine schedule.
            s = 0.008
            steps = cfg.n_timesteps + 1
            t = torch.linspace(0, cfg.n_timesteps, steps, dtype=torch.float64) / cfg.n_timesteps
            f = torch.cos(((t + s) / (1 + s)) * math.pi * 0.5) ** 2
            alpha_bar = f / f[0]
            betas = 1.0 - (alpha_bar[1:] / alpha_bar[:-1])
            return torch.clamp(betas, min=1e-6, max=0.999).to(torch.float32)

        raise ValueError(f"Unknown schedule: {cfg.schedule}")

    @staticmethod
    def _extract(coeffs: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        """
        Gather per-sample coefficients by timestep and reshape to broadcast over H.
        """
        out = coeffs.gather(0, t)
        return out.view(-1, *([1] * (len(x_shape) - 1)))

    def sample_timesteps(self, batch_size: int, device: Optional[torch.device] = None) -> torch.Tensor:
        d = device if device is not None else self.device
        return torch.randint(low=0, high=self.cfg.n_timesteps, size=(batch_size,), device=d, dtype=torch.long)

    def q_sample(self, h0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample from q(H_t|H_0):
            H_t = sqrt(alpha_bar_t) * H_0 + sqrt(1 - alpha_bar_t) * eps, eps~N(0, I)
        """
        if noise is None:
            noise = torch.randn_like(h0)
        sqrt_ab = self._extract(self.sqrt_alpha_bars, t, h0.shape)
        sqrt_1mab = self._extract(self.sqrt_one_minus_alpha_bars, t, h0.shape)
        ht = sqrt_ab * h0 + sqrt_1mab * noise
        return ht, noise

