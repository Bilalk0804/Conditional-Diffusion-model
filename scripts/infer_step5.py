import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader

from data.dataset import ChannelDatasetConfig, OFDMChannelDataset
from inference.reverse_diffusion import ConditionalDDPMSampler
from models.conditioning import PilotInterpolator
from models.diffusion_forward import DDPMScheduler, DiffusionConfig
from models.unet_conditional import ConditionalUNet


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = r"z:\Diffusion model\scripts\outputs"
    ckpt_path = os.path.join(out_dir, "cond_unet_step4.pt")

    # Build a small evaluation batch.
    ds = OFDMChannelDataset(
        ChannelDatasetConfig(
            n_samples=8,
            n_subcarriers=128,
            n_symbols=14,
            snr_db=10.0,
            pilot_spacing_subc=4,
            pilot_spacing_sym=2,
        )
    )
    dl = DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(dl))

    y = batch["Y"].to(device).float()
    pilot_mask = batch["pilot_mask"].to(device).float()

    # Recreate model/scheduler and load trained weights from Step 4.
    model = ConditionalUNet(base_ch=64, t_emb_dim=128, in_ch=5, out_ch=2).to(device)
    interpolator = PilotInterpolator(kernel_size=9, sigma=2.0).to(device)
    scheduler = DDPMScheduler(
        DiffusionConfig(
            n_timesteps=1000,
            beta_start=1e-4,
            beta_end=2e-2,
            schedule="linear",
        ),
        device=device,
    )

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    sampler = ConditionalDDPMSampler(model, scheduler, interpolator, device=device)

    out_shape = (y.shape[0], 2, y.shape[2], y.shape[3])  # [B,2,K,M]
    h_hat = sampler.sample(y=y, pilot_mask=pilot_mask, out_shape=out_shape)
    print("H_hat shape:", tuple(h_hat.shape))

    save_path = os.path.join(out_dir, "step5_h_hat.pt")
    torch.save({"H_hat": h_hat.cpu()}, save_path)
    print(f"Saved inferred channels: {save_path}")


if __name__ == "__main__":
    main()

