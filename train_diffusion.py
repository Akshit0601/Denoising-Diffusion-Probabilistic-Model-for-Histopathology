#!/usr/bin/env python3
"""
Main Training Script for Unconditional DDPM/DDIM Diffusion Model.
Trains a 2D UNet on Histopathology images from Kaggle (rushilprajapati/data-final)
at 128x128 RGB resolution. Configuration is loaded from diffusion_config.yaml.
"""

import argparse
import copy
import os
from typing import Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torchvision.utils import make_grid, save_image
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from diffusion_config import default_diffusion_config, DiffusionConfig
from src.diffusion_model import UNet2D
from src.noise_scheduler import NoiseScheduler
from src.diffusion_dataset import get_diffusion_dataloaders


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Converts [-1, 1] normalized images to [0, 1] for visual display."""
    return torch.clamp(tensor * 0.5 + 0.5, 0.0, 1.0)


def ema_decay_at(step: int, max_decay: float) -> float:
    """EMA warmup: decay ramps up from ~0.1 so EMA tracks the model early instead of staying at init."""
    return min(max_decay, (1.0 + step) / (10.0 + step))


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Updates Exponential Moving Average (EMA) weights."""
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)


def save_checkpoint(payload: dict, path: str) -> None:
    """Writes to a temp file then renames, so a crash mid-save never corrupts the existing checkpoint."""
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def train_one_epoch(
    model: nn.Module,
    ema_model: nn.Module,
    scheduler: NoiseScheduler,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    cfg: DiffusionConfig,
    global_step: int,
) -> Tuple[float, int]:
    model.train()
    criterion = nn.MSELoss()
    use_amp = cfg.use_amp and device.type == "cuda"

    total_loss = 0.0
    num_batches = 0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(train_loader, desc="Training Diffusion", leave=False)
    for step, x_0 in enumerate(pbar, start=1):
        x_0 = x_0.to(device, non_blocking=True)
        batch_size = x_0.size(0)
        t = torch.randint(0, cfg.num_timesteps, (batch_size,), device=device, dtype=torch.long)

        with torch.cuda.amp.autocast(enabled=use_amp):
            x_t, noise = scheduler.q_sample(x_0, t)
            pred_noise = model(x_t, t)
            loss = criterion(pred_noise, noise) / cfg.grad_accum_steps

        scaler.scale(loss).backward()

        if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            # GradScaler lowers the scale when it skips a step on inf/NaN grads; don't fold that into EMA.
            if not (use_amp and scaler.get_scale() < scale_before):
                global_step += 1
                update_ema(ema_model, model, ema_decay_at(global_step, cfg.ema_decay))

        raw_loss = loss.item() * cfg.grad_accum_steps
        total_loss += raw_loss
        num_batches += 1
        pbar.set_postfix({"mse": f"{raw_loss:.4f}"})

    return total_loss / max(num_batches, 1), global_step


def build_model_from_config(cfg: DiffusionConfig, device: torch.device) -> UNet2D:
    return UNet2D(
        in_channels=cfg.channels,
        out_channels=cfg.channels,
        img_size=cfg.img_size,
        base_channels=cfg.base_channels,
        channel_mults=cfg.channel_mults,
        num_res_blocks=cfg.num_res_blocks,
        attention_resolutions=cfg.attention_resolutions,
        dropout=cfg.dropout,
        time_emb_dim=cfg.time_emb_dim,
    ).to(device)


def train_diffusion(cfg: DiffusionConfig = default_diffusion_config, resume: Optional[str] = None) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    print("[Data Pipeline] Preparing Histopathology dataset and DataLoader...")
    train_loader = get_diffusion_dataloaders(cfg=cfg, download=True)
    print(f"Dataset loaded with {len(train_loader.dataset)} images across {len(train_loader)} batches.")

    model = build_model_from_config(cfg, device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    noise_scheduler = NoiseScheduler(
        num_timesteps=cfg.num_timesteps,
        schedule=cfg.schedule,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"UNet2D params: {total_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    lr_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
    if cfg.scheduler == "cosine":
        lr_scheduler = CosineAnnealingLR(optimizer, T_max=cfg.num_epochs, eta_min=1e-6)
    elif cfg.scheduler == "step":
        lr_scheduler = StepLR(optimizer, step_size=50, gamma=0.5)

    use_amp = cfg.use_amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 1
    global_step = 0
    if resume:
        if not os.path.exists(resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        print(f"Resuming from checkpoint: {resume}")
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1

        if "global_step" in ckpt:
            global_step = ckpt["global_step"]
            ema_model.load_state_dict(ckpt["ema_state_dict"])
            if lr_scheduler is not None and ckpt.get("lr_scheduler_state_dict") is not None:
                lr_scheduler.load_state_dict(ckpt["lr_scheduler_state_dict"])
            if ckpt.get("scaler_state_dict"):
                scaler.load_state_dict(ckpt["scaler_state_dict"])
        else:
            # Legacy checkpoint (pre-resume support): no step count, LR schedule or scaler state.
            # Its EMA was built with decay 0.9999 and no warmup, so it is still mostly random init:
            # restart EMA from the trained weights instead.
            steps_per_epoch = -(-len(train_loader) // cfg.grad_accum_steps)
            global_step = ckpt["epoch"] * steps_per_epoch
            ema_model.load_state_dict(ckpt["model_state_dict"])
            if lr_scheduler is not None:
                # The loaded optimizer state already carries the post-epoch LR; just align the counter.
                lr_scheduler.last_epoch = ckpt["epoch"]
                lr_scheduler._last_lr = [g["lr"] for g in optimizer.param_groups]
            print("  Legacy checkpoint: EMA re-initialised from model weights, LR schedule fast-forwarded.")

        print(f"  Continuing at epoch {start_epoch} (optimizer step {global_step}).")

    writer = SummaryWriter(log_dir=cfg.log_dir, purge_step=start_epoch if resume else None)
    print(f"TensorBoard logging to: {cfg.log_dir}")

    print("\nStarting Diffusion Training:")
    print(f"  Dataset       : {cfg.dataset_name} ({cfg.kaggle_dataset_slug}, class={cfg.target_class})")
    print(f"  Image size    : {cfg.channels}x{cfg.img_size}x{cfg.img_size}")
    print(f"  Epochs        : {cfg.num_epochs}")
    print(f"  Batch size    : {cfg.batch_size} (grad_accum={cfg.grad_accum_steps}, eff={cfg.batch_size * cfg.grad_accum_steps})")
    print(f"  Timesteps/Sch : {cfg.num_timesteps} / {cfg.schedule}")
    print(f"  AMP / EMA     : {use_amp} / {cfg.ema_decay}")
    print("-" * 70)

    for epoch in range(start_epoch, cfg.num_epochs + 1):
        avg_loss, global_step = train_one_epoch(
            model=model,
            ema_model=ema_model,
            scheduler=noise_scheduler,
            train_loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            cfg=cfg,
            global_step=global_step,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        if lr_scheduler is not None:
            lr_scheduler.step()

        writer.add_scalar("Loss/Train_MSE", avg_loss, epoch)
        writer.add_scalar("LR/learning_rate", current_lr, epoch)

        if epoch % cfg.sample_interval_epochs == 0 or epoch == cfg.num_epochs:
            samples = noise_scheduler.sample_ddim(
                model=ema_model,
                shape=(cfg.num_eval_samples, cfg.channels, cfg.img_size, cfg.img_size),
                device=device,
                steps=cfg.ddim_steps,
                eta=cfg.ddim_eta,
                use_amp=use_amp,
            )
            disp = denormalize(samples.cpu())
            grid = make_grid(disp, nrow=4, normalize=False)
            writer.add_image("Visuals/DDIM_Samples", grid, epoch)

            os.makedirs("outputs", exist_ok=True)
            save_image(grid, os.path.join("outputs", f"diffusion_samples_epoch_{epoch:03d}.png"))

        # Diffusion training loss barely tracks sample quality, so there is no "best by loss" checkpoint.
        # Use latest_diffusion.pt (EMA weights) for sampling, and FID via evaluate_diffusion.py for selection.
        ckpt_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "lr_scheduler_state_dict": lr_scheduler.state_dict() if lr_scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict(),
            "loss": avg_loss,
            "config": cfg,
        }
        save_checkpoint(ckpt_payload, os.path.join(cfg.checkpoint_dir, "latest_diffusion.pt"))

        writer.add_scalar("EMA/decay", ema_decay_at(global_step, cfg.ema_decay), epoch)
        print(f"Epoch [{epoch:03d}/{cfg.num_epochs:03d}] MSE Loss: {avg_loss:.5f} | LR: {current_lr:.6f} | step {global_step}")

    writer.close()
    print("-" * 70)
    print(f"Diffusion Training completed! Checkpoint: {os.path.join(cfg.checkpoint_dir, 'latest_diffusion.pt')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train unconditional DDPM/DDIM diffusion model")
    parser.add_argument(
        "--resume",
        type=str,
        nargs="?",
        const=os.path.join(default_diffusion_config.checkpoint_dir, "latest_diffusion.pt"),
        default=None,
        help="Resume from a checkpoint (bare --resume uses checkpoints/diffusion/latest_diffusion.pt)",
    )
    args = parser.parse_args()
    train_diffusion(default_diffusion_config, resume=args.resume)
