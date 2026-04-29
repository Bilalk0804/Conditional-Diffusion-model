import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader

from data.dataset import ChannelDatasetConfig, OFDMChannelDataset
from models.conditioning import PilotInterpolator
from models.unet_conditional import ConditionalUNet


def main():
    ds = OFDMChannelDataset(
        ChannelDatasetConfig(
            n_samples=8,
            n_subcarriers=128,
            n_symbols=14,
            snr_db=10.0,
        )
    )
    dl = DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(dl))

    h_noisy = batch["H"].float()
    y = batch["Y"].float()
    pilot_mask = batch["pilot_mask"].float()
    t = torch.randint(0, 1000, (h_noisy.shape[0],), dtype=torch.long)

    interp = PilotInterpolator(kernel_size=9, sigma=2.0)
    y_interp = interp(y, pilot_mask)

    model = ConditionalUNet(base_ch=64, t_emb_dim=128, in_ch=5, out_ch=2)
    eps_pred = model(h_noisy, t, y_interp, pilot_mask)

    print("h_noisy:", tuple(h_noisy.shape))
    print("y_interp:", tuple(y_interp.shape))
    print("pilot_mask:", tuple(pilot_mask.shape))
    print("eps_pred:", tuple(eps_pred.shape))


if __name__ == "__main__":
    main()

