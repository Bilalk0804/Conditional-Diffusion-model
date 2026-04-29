import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data.dataset import ChannelDatasetConfig, OFDMChannelDataset
from models.conditioning import PilotInterpolator
from models.diffusion_forward import DDPMScheduler, DiffusionConfig
from models.unet_conditional import ConditionalUNet
from training.trainer import DiffusionTrainer, TrainConfig


def main():
    # Dataset from Step 1: paired (H, Y, pilot_mask) generated via Y = XH + N.
    ds_cfg = ChannelDatasetConfig(
        n_samples=3000,
        n_subcarriers=128,
        n_symbols=14,
        snr_db=10.0,
        pilot_spacing_subc=4,
        pilot_spacing_sym=2,
    )
    train_ds = OFDMChannelDataset(ds_cfg)

    # Forward diffusion from Step 2.
    diff_cfg = DiffusionConfig(
        n_timesteps=1000,
        beta_start=1e-4,
        beta_end=2e-2,
        schedule="linear",
    )
    scheduler = DDPMScheduler(diff_cfg)

    # Conditional score network from Step 3.
    model = ConditionalUNet(
        base_ch=64,
        t_emb_dim=128,
        in_ch=5,   # [H_t(2), Y_interp(2), pilot_mask(1)]
        out_ch=2,  # predicted noise on real/imag of H_t
    )
    interpolator = PilotInterpolator(kernel_size=9, sigma=2.0)

    train_cfg = TrainConfig(
        epochs=20,
        batch_size=16,
        learning_rate=2e-4,
        log_every=20,
    )
    trainer = DiffusionTrainer(model, scheduler, interpolator, train_cfg)
    trainer.fit(train_ds)


if __name__ == "__main__":
    main()

