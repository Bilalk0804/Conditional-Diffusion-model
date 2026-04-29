from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import Dataset

from data.channel_simulator import TDLChannelConfig, TDLChannelSimulator
from data.pilot_simulator import PilotConfig, apply_measurement_model, generate_pilot_grid
from data.utils import stack_complex


@dataclass
class ChannelDatasetConfig:
    n_samples: int = 2000
    batch_generation_size: int = 64
    n_subcarriers: int = 128
    n_symbols: int = 14
    snr_db: float = 15.0
    pilot_spacing_subc: int = 4
    pilot_spacing_sym: int = 2
    seed: int = 1234


class OFDMChannelDataset(Dataset):
    """
    Dataset for conditional diffusion channel estimation.
    Each item returns:
      - H_ri: [2, K, M] stacked real/imag true channel
      - Y_ri: [2, K, M] stacked real/imag noisy pilot observation
      - X_ri: [2, K, M] stacked real/imag known pilot symbols
      - pilot_mask: [1, K, M] pilot positions
    """

    def __init__(self, cfg: ChannelDatasetConfig):
        self.cfg = cfg
        ch_cfg = TDLChannelConfig(
            n_subcarriers=cfg.n_subcarriers,
            n_symbols=cfg.n_symbols,
            random_seed=cfg.seed,
        )
        pilot_cfg = PilotConfig(
            n_subcarriers=cfg.n_subcarriers,
            n_symbols=cfg.n_symbols,
            pilot_spacing_subc=cfg.pilot_spacing_subc,
            pilot_spacing_sym=cfg.pilot_spacing_sym,
            snr_db=cfg.snr_db,
            random_seed=cfg.seed + 1,
        )
        self.channel_sim = TDLChannelSimulator(ch_cfg)
        self.X, self.pilot_mask = generate_pilot_grid(pilot_cfg)
        self.rng = np.random.default_rng(cfg.seed + 2)

        self.H, self.Y = self._generate_all()

    def _generate_all(self):
        H_list = []
        Y_list = []
        remaining = self.cfg.n_samples
        while remaining > 0:
            bs = min(self.cfg.batch_generation_size, remaining)
            H_b = self.channel_sim.sample_frequency_response(bs)
            Y_b = apply_measurement_model(H_b, self.X, self.cfg.snr_db, self.rng)
            H_list.append(H_b)
            Y_list.append(Y_b)
            remaining -= bs
        return np.concatenate(H_list, axis=0), np.concatenate(Y_list, axis=0)

    def __len__(self):
        return self.cfg.n_samples

    def __getitem__(self, idx):
        H = self.H[idx]  # [K, M] complex
        Y = self.Y[idx]  # [K, M] complex
        X = self.X       # [K, M] complex

        H_ri = stack_complex(H)  # [2, K, M]
        Y_ri = stack_complex(Y)  # [2, K, M]
        X_ri = stack_complex(X)  # [2, K, M]
        mask = self.pilot_mask[None, :, :].astype(np.float32)  # [1, K, M]

        return {
            "H": torch.from_numpy(H_ri),
            "Y": torch.from_numpy(Y_ri),
            "X": torch.from_numpy(X_ri),
            "pilot_mask": torch.from_numpy(mask),
        }

