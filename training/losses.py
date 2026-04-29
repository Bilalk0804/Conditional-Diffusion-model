import torch
import torch.nn.functional as F


def ddpm_noise_prediction_loss(noise_true: torch.Tensor, noise_pred: torch.Tensor) -> torch.Tensor:
    """
    DDPM training objective:
      L = E[ ||epsilon - epsilon_theta(H_t, t, cond)||^2 ].
    """
    return F.mse_loss(noise_pred, noise_true)

