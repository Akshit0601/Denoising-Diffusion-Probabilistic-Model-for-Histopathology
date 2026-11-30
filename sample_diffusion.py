#!/usr/bin/env python3
"""
Generate synthetic Histopathology images from a trained Diffusion checkpoint
using either DDIM (fast) or DDPM (full chain) sampling.

Usage:
    python sample_diffusion.py --n 16 --steps 50
    python sample_diffusion.py --n 32 --sampler ddpm --output-dir outputs/histopathology_samples
"""

import argparse
import os
import torch
from torchvision.utils import make_grid, save_image

from diffusion_config import default_diffusion_config, DiffusionConfig
from src.diffusion_model import UNet2D
from src.noise_scheduler import NoiseScheduler


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Converts [-1, 1] normalized images to [0, 1]."""
    return torch.clamp(tensor * 0.5 + 0.5, 0.0, 1.0)


def generate_samples(
    n: int = 16,
    sampler: str = "ddim",
    steps: int = 50,
    eta: float = 0.0,
    ckpt_path: str = "checkpoints/diffusion/best_diffusion.pt",
    output_dir: str = "outputs/diffusion_samples",
    batch_size: int = 16,
    use_ema: bool = True,
    grid_cols: int = 4,
    device: str = None,
) -> None:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)

    if not os.path.exists(ckpt_path):
        alt_path = ckpt_path.replace("best_", "latest_")
        if os.path.exists(alt_path):
            print(f"[Warning] '{ckpt_path}' not found, falling back to '{alt_path}'")
            ckpt_path = alt_path
        else:
            raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    print(f"Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cfg: DiffusionConfig = checkpoint.get("config", default_diffusion_config)

    model = UNet2D(
        in_channels=cfg.channels,
        out_channels=cfg.channels,
        img_size=cfg.img_size,
        base_channels=cfg.base_channels,
        channel_mults=cfg.channel_mults,
        num_res_blocks=cfg.num_res_blocks,
        attention_resolutions=cfg.attention_resolutions,
        dropout=cfg.dropout,
        time_emb_dim=cfg.time_emb_dim,
    ).to(dev)

    state_key = "ema_state_dict" if (use_ema and "ema_state_dict" in checkpoint) else "model_state_dict"
    model.load_state_dict(checkpoint[state_key])
    model.eval()
    print(f"Loaded weights from '{state_key}' (epoch {checkpoint.get('epoch', '?')}).")

    scheduler = NoiseScheduler(
        num_timesteps=cfg.num_timesteps,
        schedule=cfg.schedule,
    ).to(dev)

    os.makedirs(output_dir, exist_ok=True)
    ind_dir = os.path.join(output_dir, "individuals")
    os.makedirs(ind_dir, exist_ok=True)

    all_images = []
    remaining = n
    use_amp = cfg.use_amp and dev.type == "cuda"

    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        shape = (cur_bs, cfg.channels, cfg.img_size, cfg.img_size)
        if sampler.lower() == "ddim":
            imgs = scheduler.sample_ddim(model, shape, dev, steps=steps, eta=eta, use_amp=use_amp)
        elif sampler.lower() == "ddpm":
            imgs = scheduler.sample_ddpm(model, shape, dev, use_amp=use_amp)
        else:
            raise ValueError(f"Unknown sampler '{sampler}'. Choose 'ddim' or 'ddpm'.")
        all_images.append(denormalize(imgs.cpu()))
        remaining -= cur_bs

    samples = torch.cat(all_images, dim=0)
    grid = make_grid(samples, nrow=grid_cols, normalize=False, padding=2)
    grid_path = os.path.join(output_dir, f"grid_{n}_samples.png")
    save_image(grid, grid_path)

    for idx, img in enumerate(samples, start=1):
        save_image(img, os.path.join(ind_dir, f"sample_{idx:04d}.png"))

    print(f"Saved {n} samples to '{output_dir}' (grid: '{grid_path}').")


def main():
    parser = argparse.ArgumentParser(description="Sample synthetic Histopathology images from Diffusion model")
    parser.add_argument("--n", type=int, default=16, help="Number of images to generate")
    parser.add_argument("--sampler", type=str, default="ddim", choices=["ddim", "ddpm"], help="Sampling method")
    parser.add_argument("--steps", type=int, default=50, help="DDIM sampling steps")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM stochasticity eta (0=deterministic)")
    parser.add_argument("--ckpt", type=str, default="checkpoints/diffusion/best_diffusion.pt", help="Checkpoint path")
    parser.add_argument("--output-dir", type=str, default="outputs/diffusion_samples", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=16, help="Generation batch size")
    parser.add_argument("--grid-cols", type=int, default=4, help="Columns in saved image grid")
    parser.add_argument("--no-ema", action="store_true", help="Use raw model weights instead of EMA")
    args = parser.parse_args()

    generate_samples(
        n=args.n,
        sampler=args.sampler,
        steps=args.steps,
        eta=args.eta,
        ckpt_path=args.ckpt,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        use_ema=not args.no_ema,
        grid_cols=args.grid_cols,
    )


if __name__ == "__main__":
    main()
