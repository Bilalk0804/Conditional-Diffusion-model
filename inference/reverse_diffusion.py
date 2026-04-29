from typing import Optional

import torch

from models.conditioning import PilotInterpolator
from models.diffusion_forward import DDPMScheduler
from models.unet_conditional import ConditionalUNet


class ConditionalDDPMSampler:
    """
    Reverse DDPM sampler for pilot-conditioned channel estimation.

    Starts from Gaussian noise H_T and iteratively denoises to produce H_hat.
    """

    def __init__(
        self,
        model: ConditionalUNet,
        scheduler: DDPMScheduler,
        interpolator: PilotInterpolator,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.scheduler = scheduler
        self.interpolator = interpolator
        self.device = device if device is not None else torch.device("cpu")
        self.model.to(self.device).eval()
        self.interpolator.to(self.device).eval()

    @torch.no_grad()
    def p_sample_step(self, h_t: torch.Tensor, t_scalar: int, y_interp: torch.Tensor, pilot_mask: torch.Tensor) -> torch.Tensor:
        """
        One reverse step:
            x_{t-1} = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta) + sigma_t * z
        """
        bsz = h_t.shape[0]
        t = torch.full((bsz,), t_scalar, device=h_t.device, dtype=torch.long)
        eps_theta = self.model(h_t, t, y_interp, pilot_mask)

        betas = self.scheduler.betas
        alphas = self.scheduler.alphas
        alpha_bars = self.scheduler.alpha_bars

        beta_t = betas[t_scalar]
        alpha_t = alphas[t_scalar]
        alpha_bar_t = alpha_bars[t_scalar]
        alpha_bar_prev = alpha_bars[t_scalar - 1] if t_scalar > 0 else torch.tensor(1.0, device=h_t.device)

        coef1 = 1.0 / torch.sqrt(alpha_t)
        coef2 = beta_t / torch.sqrt(1.0 - alpha_bar_t)
        mean = coef1 * (h_t - coef2 * eps_theta)

        if t_scalar == 0:
            return mean

        # DDPM posterior variance beta_tilde_t.
        beta_tilde = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        noise = torch.randn_like(h_t)
        return mean + torch.sqrt(beta_tilde) * noise

    @torch.no_grad()
    def sample(self, y: torch.Tensor, pilot_mask: torch.Tensor, out_shape) -> torch.Tensor:
        """
        Full reverse loop from t=T-1 ... 0 conditioned on pilot observations.
        """
        y = y.to(self.device).float()
        pilot_mask = pilot_mask.to(self.device).float()
        y_interp = self.interpolator(y, pilot_mask)

        h_t = torch.randn(out_shape, device=self.device)
        for t in reversed(range(self.scheduler.cfg.n_timesteps)):
            h_t = self.p_sample_step(h_t, t, y_interp, pilot_mask)
        return h_t

