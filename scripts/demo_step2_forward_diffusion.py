import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib.pyplot as plt
import torch

from data.dataset import ChannelDatasetConfig, OFDMChannelDataset
from models.diffusion_forward import DDPMScheduler, DiffusionConfig


def main():
    out_dir = r"z:\Diffusion model\scripts\outputs"
    os.makedirs(out_dir, exist_ok=True)

    # Small sample from Step 1 dataset.
    ds = OFDMChannelDataset(
        ChannelDatasetConfig(
            n_samples=1,
            n_subcarriers=128,
            n_symbols=14,
            snr_db=10.0,
            pilot_spacing_subc=4,
            pilot_spacing_sym=2,
        )
    )
    sample = ds[0]
    h0 = sample["H"].unsqueeze(0).float()  # [1, 2, K, M]

    scheduler = DDPMScheduler(
        DiffusionConfig(
            n_timesteps=1000,
            beta_start=1e-4,
            beta_end=2e-2,
            schedule="linear",
        )
    )

    steps = [0, 50, 200, 500, 900]
    maps = []
    for s in steps:
        t = torch.tensor([s], dtype=torch.long)
        ht, _ = scheduler.q_sample(h0, t)
        # Visualize magnitude sqrt(Re^2 + Im^2) for wireless channel intuition.
        mag = torch.sqrt(ht[0, 0] ** 2 + ht[0, 1] ** 2).numpy()
        maps.append(mag)

    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 3), constrained_layout=True)
    for ax, step, mag in zip(axes, steps, maps):
        im = ax.imshow(mag, aspect="auto", origin="lower", cmap="viridis")
        ax.set_title(f"t={step}")
        ax.set_xlabel("OFDM symbol")
        ax.set_ylabel("Subcarrier")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Forward Diffusion on Channel Grid |H_t|")
    save_path = os.path.join(out_dir, "step2_forward_diffusion.png")
    fig.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()

