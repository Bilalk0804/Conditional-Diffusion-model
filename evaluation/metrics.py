import torch


def nmse_db(h_true: torch.Tensor, h_est: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    NMSE in dB for channel tensors in stacked real/imag format [B,2,K,M].

    NMSE = E[||H - H_hat||^2 / ||H||^2]
    """
    if h_true.shape != h_est.shape:
        raise ValueError("h_true and h_est must have identical shape.")
    err_pow = torch.sum((h_true - h_est) ** 2, dim=(1, 2, 3))
    ref_pow = torch.sum(h_true**2, dim=(1, 2, 3)).clamp_min(eps)
    nmse = err_pow / ref_pow
    return 10.0 * torch.log10(nmse.clamp_min(eps))

