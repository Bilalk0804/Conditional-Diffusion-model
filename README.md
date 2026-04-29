# Conditional Diffusion Model for OFDM Channel Estimation

This repository implements a pilot-conditioned diffusion model (DDPM) for OFDM channel estimation. It includes a synthetic OFDM channel simulator, pilot measurement model, conditional UNet score network, training loop, reverse diffusion sampler, and evaluation baselines (LS and linear interpolation).

## What’s inside

- **data/**: Synthetic TDL channel simulator and OFDM pilot measurement pipeline.
- **models/**: Conditional UNet and forward diffusion scheduler.
- **training/**: DDPM noise-prediction training loop.
- **inference/**: Reverse diffusion sampler for channel reconstruction.
- **evaluation/**: Baselines and NMSE metric.
- **scripts/**: End-to-end demo scripts (dataset → diffusion → model → train → infer → evaluate).

## Installation

This project uses Python and PyTorch.

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\\Scripts\\activate
pip install torch numpy matplotlib
```

> Note: The demo scripts currently save outputs to a local Windows path (`z:\Diffusion model\scripts\outputs`). Update the `out_dir` variables in the scripts if you want a different output directory.

## Quickstart (Step-by-step demos)

Run the scripts in order from the project root:

```bash
python scripts/demo_step1_dataset.py
python scripts/demo_step2_forward_diffusion.py
python scripts/demo_step3_model_forward.py
python scripts/train_step4.py
python scripts/infer_step5.py
python scripts/evaluate_step6.py
```

### What each step does

1. **Step 1 – Dataset sanity check** (`demo_step1_dataset.py`)
   - Builds a small OFDM dataset and prints tensor shapes.

2. **Step 2 – Forward diffusion visualization** (`demo_step2_forward_diffusion.py`)
   - Applies DDPM forward diffusion and saves magnitude plots across timesteps.

3. **Step 3 – Model forward pass** (`demo_step3_model_forward.py`)
   - Runs a conditional UNet forward pass on a small batch.

4. **Step 4 – Training** (`train_step4.py`)
   - Trains the conditional UNet to predict diffusion noise.
   - Saves checkpoint (`cond_unet_step4.pt`) and training loss plot.

5. **Step 5 – Inference** (`infer_step5.py`)
   - Loads the trained model and reconstructs channels from pilots.

6. **Step 6 – Evaluation** (`evaluate_step6.py`)
   - Compares diffusion reconstruction vs. LS and linear interpolation baselines.
   - Prints NMSE in dB and saves comparison plots.

## Data shapes and conventions

- Channel grid: **[K, M]** = **[subcarriers, OFDM symbols]**
- Real/imag stacking: tensors are stored as **[2, K, M]**
- Batch format: **[B, 2, K, M]**
- Pilot mask: **[B, 1, K, M]**

## Model overview

- **Forward diffusion**: `DDPMScheduler` in `models/diffusion_forward.py`
- **Conditional score network**: `ConditionalUNet` in `models/unet_conditional.py`
- **Conditioning**: `PilotInterpolator` in `models/conditioning.py` creates a dense pilot prior.
- **Training**: `DiffusionTrainer` in `training/trainer.py` optimizes noise prediction.
- **Sampling**: `ConditionalDDPMSampler` in `inference/reverse_diffusion.py` performs reverse diffusion.

## Configuration tips

You can adjust dataset size, SNR, pilot spacing, and diffusion steps by editing the config blocks in:

- `scripts/demo_step1_dataset.py`
- `scripts/train_step4.py`
- `scripts/infer_step5.py`
- `scripts/evaluate_step6.py`

## License

No license file is present in this repository. If you intend to distribute this project, consider adding one (e.g., MIT, Apache-2.0).