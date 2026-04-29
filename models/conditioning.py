import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel2d(kernel_size: int = 9, sigma: float = 2.0, device=None) -> torch.Tensor:
    coords = torch.arange(kernel_size, dtype=torch.float32, device=device) - (kernel_size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2 * sigma * sigma))
    g = g / g.sum()
    kernel2d = torch.outer(g, g)
    kernel2d = kernel2d / kernel2d.sum()
    return kernel2d


class PilotInterpolator(nn.Module):
    """
    Builds dense pilot conditioning map from sparse pilot observations.

    For OFDM channel estimation, the receiver knows only pilot tones reliably.
    We convert sparse Y on pilot positions to a dense coarse prior using
    normalized 2D smoothing:
        Y_interp = (K * (Y * M)) / (K * M + eps)
    where M is pilot mask and K is a Gaussian kernel.
    """

    def __init__(self, kernel_size: int = 9, sigma: float = 2.0, eps: float = 1e-6):
        super().__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.eps = eps

    def forward(self, y: torch.Tensor, pilot_mask: torch.Tensor) -> torch.Tensor:
        # y: [B,2,K,M], pilot_mask: [B,1,K,M]
        if y.ndim != 4 or pilot_mask.ndim != 4:
            raise ValueError("Expected y=[B,2,K,M], pilot_mask=[B,1,K,M].")
        if y.shape[0] != pilot_mask.shape[0] or y.shape[2:] != pilot_mask.shape[2:]:
            raise ValueError("Batch/spatial dimensions of y and pilot_mask must match.")

        kernel = _gaussian_kernel2d(self.kernel_size, self.sigma, device=y.device)
        kernel = kernel.view(1, 1, self.kernel_size, self.kernel_size)
        padding = self.kernel_size // 2

        # Apply same smoothing kernel independently on real/imag channels.
        num = F.conv2d(y * pilot_mask, kernel.expand(2, 1, -1, -1), padding=padding, groups=2)
        den = F.conv2d(pilot_mask, kernel, padding=padding).clamp_min(self.eps)
        interp = num / den

        # Preserve exact pilot observations where pilots exist.
        pilot_locations = pilot_mask > 0.5
        interp = torch.where(pilot_locations.expand_as(interp), y, interp)
        return interp

