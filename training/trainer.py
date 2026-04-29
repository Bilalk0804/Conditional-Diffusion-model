import os
from dataclasses import dataclass
from typing import Dict, List

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from models.conditioning import PilotInterpolator
from models.diffusion_forward import DDPMScheduler, DiffusionConfig
from models.unet_conditional import ConditionalUNet
from training.losses import ddpm_noise_prediction_loss


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 2e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    log_every: int = 10
    out_dir: str = r"z:\Diffusion model\scripts\outputs"
    ckpt_name: str = "cond_unet_step4.pt"


class DiffusionTrainer:
    """
    Trainer for conditional DDPM channel estimation.

    Training target is the injected forward noise epsilon, not channel H directly.
    This objective stabilizes learning and aligns with DDPM reverse derivation.
    """

    def __init__(
        self,
        model: ConditionalUNet,
        scheduler: DDPMScheduler,
        interpolator: PilotInterpolator,
        cfg: TrainConfig,
    ):
        self.model = model
        self.scheduler = scheduler
        self.interpolator = interpolator
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.model.to(self.device)
        self.interpolator.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self.history: Dict[str, List[float]] = {"train_loss": []}

    def _train_epoch(self, loader: DataLoader, epoch_idx: int) -> float:
        self.model.train()
        running = 0.0
        n = 0
        for step, batch in enumerate(loader, start=1):
            h0 = batch["H"].to(self.device, non_blocking=True).float()
            y = batch["Y"].to(self.device, non_blocking=True).float()
            pilot_mask = batch["pilot_mask"].to(self.device, non_blocking=True).float()

            bsz = h0.shape[0]
            t = self.scheduler.sample_timesteps(bsz, device=self.device)
            ht, noise = self.scheduler.q_sample(h0, t)

            y_interp = self.interpolator(y, pilot_mask)
            noise_pred = self.model(ht, t, y_interp, pilot_mask)
            loss = ddpm_noise_prediction_loss(noise_true=noise, noise_pred=noise_pred)

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
            self.optimizer.step()

            running += loss.item() * bsz
            n += bsz

            if step % self.cfg.log_every == 0:
                print(f"[Epoch {epoch_idx+1}] Step {step}/{len(loader)} | loss={loss.item():.6f}")

        return running / max(1, n)

    def fit(self, train_dataset) -> Dict[str, List[float]]:
        loader = DataLoader(
            train_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=False,
        )

        os.makedirs(self.cfg.out_dir, exist_ok=True)
        for epoch in range(self.cfg.epochs):
            epoch_loss = self._train_epoch(loader, epoch)
            self.history["train_loss"].append(epoch_loss)
            print(f"[Epoch {epoch+1}/{self.cfg.epochs}] avg_train_loss={epoch_loss:.6f}")

        ckpt_path = os.path.join(self.cfg.out_dir, self.cfg.ckpt_name)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "train_history": self.history,
                "diffusion_config": self.scheduler.cfg.__dict__,
                "train_config": self.cfg.__dict__,
            },
            ckpt_path,
        )
        print(f"Saved checkpoint: {ckpt_path}")

        self._save_loss_plot()
        return self.history

    def _save_loss_plot(self):
        losses = self.history["train_loss"]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(losses, marker="o")
        ax.set_title("DDPM Training Loss (Noise Prediction)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        save_path = os.path.join(self.cfg.out_dir, "step4_train_loss.png")
        fig.savefig(save_path, dpi=150)
        print(f"Saved plot: {save_path}")

