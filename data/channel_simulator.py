from dataclasses import dataclass
import numpy as np


@dataclass
class TDLChannelConfig:
    n_subcarriers: int = 128
    n_symbols: int = 14
    subcarrier_spacing_hz: float = 15e3
    doppler_hz: float = 30.0
    # 3GPP-like normalized tap profile (power in dB, delays in seconds).
    tap_powers_db: tuple = (0.0, -2.2, -4.0, -6.0, -8.2, -10.5)
    tap_delays_s: tuple = (0.0, 30e-9, 70e-9, 110e-9, 190e-9, 410e-9)
    random_seed: int = 7


class TDLChannelSimulator:
    """
    Generates OFDM channel frequency responses H[k, m] from a 3GPP-style
    tapped-delay-line model.

    This is a practical fallback when Sionna/QuaDRiGa are unavailable:
      H[k,m] = sum_l h_l[m] exp(-j 2pi f_k tau_l)
    where h_l[m] are Rayleigh taps with temporal correlation from Doppler.
    """

    def __init__(self, cfg: TDLChannelConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.random_seed)
        self.tap_powers = 10 ** (np.array(cfg.tap_powers_db, dtype=np.float64) / 10.0)
        self.tap_powers = self.tap_powers / np.sum(self.tap_powers)
        self.tap_delays = np.array(cfg.tap_delays_s, dtype=np.float64)
        self.n_taps = len(self.tap_powers)
        self.sym_duration = 1.0 / cfg.subcarrier_spacing_hz

    def _sample_correlated_taps(self, n_symbols: int) -> np.ndarray:
        # Gaussian approximation of Jakes correlation for simple fading dynamics.
        rho = float(np.exp(-0.5 * (2.0 * np.pi * self.cfg.doppler_hz * self.sym_duration) ** 2))
        taps = np.zeros((self.n_taps, n_symbols), dtype=np.complex64)

        init = (self.rng.standard_normal(self.n_taps) + 1j * self.rng.standard_normal(self.n_taps)) / np.sqrt(2.0)
        taps[:, 0] = np.sqrt(self.tap_powers) * init

        innovation_scale = np.sqrt(max(1e-8, 1.0 - rho**2))
        for m in range(1, n_symbols):
            w = (self.rng.standard_normal(self.n_taps) + 1j * self.rng.standard_normal(self.n_taps)) / np.sqrt(2.0)
            taps[:, m] = rho * taps[:, m - 1] + innovation_scale * np.sqrt(self.tap_powers) * w
        return taps

    def sample_frequency_response(self, batch_size: int) -> np.ndarray:
        """
        Returns:
            H: complex64 array of shape [batch, n_subcarriers, n_symbols].
        """
        k = np.arange(self.cfg.n_subcarriers, dtype=np.float64)
        freqs = (k - self.cfg.n_subcarriers // 2) * self.cfg.subcarrier_spacing_hz

        H = np.zeros((batch_size, self.cfg.n_subcarriers, self.cfg.n_symbols), dtype=np.complex64)
        for b in range(batch_size):
            taps = self._sample_correlated_taps(self.cfg.n_symbols)  # [L, M]
            # exp_term: [K, L]
            exp_term = np.exp(-1j * 2.0 * np.pi * np.outer(freqs, self.tap_delays))
            # H[k,m] = sum_l exp_term[k,l] * taps[l,m]
            H[b] = exp_term @ taps
        return H

