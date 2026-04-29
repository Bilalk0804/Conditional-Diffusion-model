import torch
import torch.nn.functional as F


def ls_estimate_from_pilots(y: torch.Tensor, x: torch.Tensor, pilot_mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Least-squares estimate on pilot locations only:
        H_LS = Y / X  (where pilots exist)
    Returns sparse LS grid with zeros at non-pilot locations.
    Inputs are stacked real/imag [B,2,K,M].
    """
    y_re, y_im = y[:, 0], y[:, 1]
    x_re, x_im = x[:, 0], x[:, 1]
    denom = (x_re**2 + x_im**2).clamp_min(eps)

    h_re = (y_re * x_re + y_im * x_im) / denom
    h_im = (y_im * x_re - y_re * x_im) / denom
    h_ls = torch.stack([h_re, h_im], dim=1)
    return h_ls * pilot_mask


def linear_interpolate_from_sparse(h_sparse: torch.Tensor, pilot_mask: torch.Tensor, n_iter: int = 8, eps: float = 1e-6) -> torch.Tensor:
    """
    Simple linear-like baseline interpolation:
    iterative local averaging on non-pilot bins while keeping pilots fixed.

    This approximates 2D linear interpolation when explicit scipy tools are
    unavailable and keeps OFDM pilot values anchored.
    """
    if h_sparse.ndim != 4 or pilot_mask.ndim != 4:
        raise ValueError("Expected h_sparse=[B,2,K,M], pilot_mask=[B,1,K,M].")

    # 4-neighbor averaging kernel.
    kernel = torch.tensor(
        [[0.0, 1.0, 0.0],
         [1.0, 0.0, 1.0],
         [0.0, 1.0, 0.0]],
        dtype=h_sparse.dtype,
        device=h_sparse.device,
    ).view(1, 1, 3, 3)

    filled = h_sparse.clone()
    known = pilot_mask

    for _ in range(n_iter):
        num = F.conv2d(filled, kernel.expand(2, 1, -1, -1), padding=1, groups=2)
        den = F.conv2d(known, kernel, padding=1).clamp_min(eps)
        avg = num / den
        filled = torch.where(known.expand_as(filled) > 0.5, h_sparse, avg)

    return filled

