import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader

from data.dataset import ChannelDatasetConfig, OFDMChannelDataset


def main():
    cfg = ChannelDatasetConfig(
        n_samples=32,
        n_subcarriers=128,
        n_symbols=14,
        snr_db=10.0,
        pilot_spacing_subc=4,
        pilot_spacing_sym=2,
    )
    ds = OFDMChannelDataset(cfg)
    dl = DataLoader(ds, batch_size=8, shuffle=True)
    batch = next(iter(dl))

    print("Batch keys:", list(batch.keys()))
    print("H shape:", tuple(batch["H"].shape))          # [B, 2, K, M]
    print("Y shape:", tuple(batch["Y"].shape))          # [B, 2, K, M]
    print("X shape:", tuple(batch["X"].shape))          # [B, 2, K, M]
    print("pilot_mask shape:", tuple(batch["pilot_mask"].shape))  # [B, 1, K, M]
    print("Pilot density:", batch["pilot_mask"].mean().item())


if __name__ == "__main__":
    main()

