from dataclasses import dataclass
import numpy as np


@dataclass
class PilotConfig:
    n_subcarriers: int = 128
    n_symbols: int = 14
    pilot_spacing_subc: int = 4
    pilot_spacing_sym: int = 2
    snr_db: float = 15.0
    random_seed: int = 11


def generate_pilot_grid(cfg: PilotConfig):
    """
    Creates pilot symbols X and mask on OFDM time-frequency grid.
    X is known at receiver; we use unit-modulus QPSK pilots.
    """
    rng = np.random.default_rng(cfg.random_seed)
    X = np.zeros((cfg.n_subcarriers, cfg.n_symbols), dtype=np.complex64)
    mask = np.zeros((cfg.n_subcarriers, cfg.n_symbols), dtype=np.float32)

    pilot_k = np.arange(0, cfg.n_subcarriers, cfg.pilot_spacing_subc)
    pilot_m = np.arange(0, cfg.n_symbols, cfg.pilot_spacing_sym)
    for k in pilot_k:
        for m in pilot_m:
            bits = rng.integers(0, 4)
            if bits == 0:
                sym = 1 + 1j
            elif bits == 1:
                sym = 1 - 1j
            elif bits == 2:
                sym = -1 + 1j
            else:
                sym = -1 - 1j
            X[k, m] = sym / np.sqrt(2.0)
            mask[k, m] = 1.0
    return X, mask


def apply_measurement_model(H: np.ndarray, X: np.ndarray, snr_db: float, rng: np.random.Generator):
    """
    Applies Y = XH + N elementwise on OFDM grid.
    H: [batch, K, M] complex
    X: [K, M] complex known pilots/data (here mostly pilot-only grid)
    Returns:
      Y: [batch, K, M] complex received grid
    """
    if H.ndim != 3:
        raise ValueError("H must have shape [batch, n_subcarriers, n_symbols].")
    signal = H * X[None, :, :]
    p_signal = np.mean(np.abs(signal) ** 2)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_var = p_signal / max(1e-12, snr_linear)
    noise = (
        rng.standard_normal(signal.shape, dtype=np.float32)
        + 1j * rng.standard_normal(signal.shape, dtype=np.float32)
    ) * np.sqrt(noise_var / 2.0)
    return signal + noise.astype(np.complex64)

