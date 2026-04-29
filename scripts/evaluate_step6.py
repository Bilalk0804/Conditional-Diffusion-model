import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from data.dataset import ChannelDatasetConfig, OFDMChannelDataset
from evaluation.baselines import linear_interpolate_from_sparse, ls_estimate_from_pilots
from evaluation.metrics import nmse_db
from inference.reverse_diffusion import ConditionalDDPMSampler
from models.conditioning import PilotInterpolator
from models.diffusion_forward import DDPMScheduler, DiffusionConfig
from models.unet_conditional import ConditionalUNet


def plot_channel_response(h_true: torch.Tensor, h_est: torch.Tensor, title: str, save_path: str):
    # h_* shape [2,K,M], stacked real/imag
    mag_true = torch.sqrt(h_true[0] ** 2 + h_true[1] ** 2).cpu().numpy()
    mag_est = torch.sqrt(h_est[0] ** 2 + h_est[1] ** 2).cpu().numpy()
    err = abs(mag_true - mag_est)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), constrained_layout=True)
    im0 = axes[0].imshow(mag_true, aspect="auto", origin="lower", cmap="viridis")
    axes[0].set_title("True |H|")
    axes[0].set_xlabel("OFDM symbol")
    axes[0].set_ylabel("Subcarrier")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(mag_est, aspect="auto", origin="lower", cmap="viridis")
    axes[1].set_title(f"Estimated |H| ({title})")
    axes[1].set_xlabel("OFDM symbol")
    axes[1].set_ylabel("Subcarrier")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(err, aspect="auto", origin="lower", cmap="magma")
    axes[2].set_title("|H|-error magnitude")
    axes[2].set_xlabel("OFDM symbol")
    axes[2].set_ylabel("Subcarrier")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(title)
    fig.savefig(save_path, dpi=150)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = r"z:\Diffusion model\scripts\outputs"
    os.makedirs(out_dir, exist_ok=True)

    # Evaluation dataset.
    eval_ds = OFDMChannelDataset(
        ChannelDatasetConfig(
            n_samples=32,
            n_subcarriers=128,
            n_symbols=14,
            snr_db=10.0,
            pilot_spacing_subc=4,
            pilot_spacing_sym=2,
            seed=2026,
        )
    )
    loader = DataLoader(eval_ds, batch_size=8, shuffle=False)

    # Load trained diffusion model.
    ckpt_path = os.path.join(out_dir, "cond_unet_step4.pt")
    model = ConditionalUNet(base_ch=64, t_emb_dim=128, in_ch=5, out_ch=2).to(device)
    interpolator = PilotInterpolator(kernel_size=9, sigma=2.0).to(device)
    scheduler = DDPMScheduler(
        DiffusionConfig(n_timesteps=1000, beta_start=1e-4, beta_end=2e-2, schedule="linear"),
        device=device,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    sampler = ConditionalDDPMSampler(model, scheduler, interpolator, device=device)

    nmse_diff_list = []
    nmse_ls_list = []
    nmse_lin_list = []

    first_batch_saved = False
    for batch in loader:
        h_true = batch["H"].to(device).float()
        y = batch["Y"].to(device).float()
        x = batch["X"].to(device).float()
        pilot_mask = batch["pilot_mask"].to(device).float()

        # Baselines.
        h_ls = ls_estimate_from_pilots(y=y, x=x, pilot_mask=pilot_mask)
        h_lin = linear_interpolate_from_sparse(h_ls, pilot_mask=pilot_mask, n_iter=10)

        # Diffusion estimate.
        out_shape = (h_true.shape[0], 2, h_true.shape[2], h_true.shape[3])
        h_hat = sampler.sample(y=y, pilot_mask=pilot_mask, out_shape=out_shape)

        nmse_ls = nmse_db(h_true, h_ls)
        nmse_lin = nmse_db(h_true, h_lin)
        nmse_diff = nmse_db(h_true, h_hat)

        nmse_ls_list.append(nmse_ls)
        nmse_lin_list.append(nmse_lin)
        nmse_diff_list.append(nmse_diff)

        if not first_batch_saved:
            plot_channel_response(
                h_true=h_true[0],
                h_est=h_ls[0],
                title="Baseline LS Channel Estimate",
                save_path=os.path.join(out_dir, "step6_true_vs_ls.png"),
            )
            plot_channel_response(
                h_true=h_true[0],
                h_est=h_lin[0],
                title="Baseline Linear-Interpolation Channel Estimate",
                save_path=os.path.join(out_dir, "step6_true_vs_linear_interp.png"),
            )
            plot_channel_response(
                h_true=h_true[0],
                h_est=h_hat[0],
                title="Diffusion Channel Estimate",
                save_path=os.path.join(out_dir, "step6_true_vs_diffusion.png"),
            )
            first_batch_saved = True

    nmse_ls_all = torch.cat(nmse_ls_list).mean().item()
    nmse_lin_all = torch.cat(nmse_lin_list).mean().item()
    nmse_diff_all = torch.cat(nmse_diff_list).mean().item()

    print("=== Step 6 Evaluation (NMSE dB, lower is better) ===")
    print(f"LS baseline              : {nmse_ls_all:.3f} dB")
    print(f"Linear interpolation     : {nmse_lin_all:.3f} dB")
    print(f"Conditional diffusion    : {nmse_diff_all:.3f} dB")
    print(f"Saved plots to: {out_dir}")


if __name__ == "__main__":
    main()

