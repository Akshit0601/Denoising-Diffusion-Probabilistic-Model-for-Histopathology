#!/usr/bin/env python3
"""
Main Training Script for Unconditional DDPM/DDIM Diffusion Model.
Trains a 2D UNet on Histopathology images from Kaggle (rushilprajapati/data-final)
at 128x128 RGB resolution. Configuration is loaded from diffusion_config.yaml.
"""

import copy
import os
from typing import Optional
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


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Updates Exponential Moving Average (EMA) weights."""
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(decay).add_(param.data, alpha=1.0 - decay)


def train_one_epoch(
    model: nn.Module,
    ema_model: nn.Module,
    scheduler: NoiseScheduler,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    cfg: DiffusionConfig,
) -> float:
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
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            update_ema(ema_model, model, cfg.ema_decay)

        raw_loss = loss.item() * cfg.grad_accum_steps
        total_loss += raw_loss
        num_batches += 1
        pbar.set_postfix({"mse": f"{raw_loss:.4f}"})

    return total_loss / max(num_batches, 1)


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


def train_diffusion(cfg: DiffusionConfig = default_diffusion_config) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    print("[Data Pipeline] Preparing Histopathology dataset and DataLoader...")
    train_loader = get_diffusion_dataloaders(
        data_dir=cfg.data_dir,
        kaggle_slug=cfg.kaggle_dataset_slug,
        target_class=cfg.target_class,
        img_size=cfg.img_size,
        channels=cfg.channels,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        download=True,
    )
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

    writer = SummaryWriter(log_dir=cfg.log_dir)
    print(f"TensorBoard logging to: {cfg.log_dir}")

    print("\nStarting Diffusion Training:")
    print(f"  Dataset       : {cfg.dataset_name} ({cfg.kaggle_dataset_slug}, class={cfg.target_class})")
    print(f"  Image size    : {cfg.channels}x{cfg.img_size}x{cfg.img_size}")
    print(f"  Epochs        : {cfg.num_epochs}")
    print(f"  Batch size    : {cfg.batch_size} (grad_accum={cfg.grad_accum_steps}, eff={cfg.batch_size * cfg.grad_accum_steps})")
    print(f"  Timesteps/Sch : {cfg.num_timesteps} / {cfg.schedule}")
    print(f"  AMP / EMA     : {use_amp} / {cfg.ema_decay}")
    print("-" * 70)

    best_loss = float("inf")

    for epoch in range(1, cfg.num_epochs + 1):
        avg_loss = train_one_epoch(
            model=model,
            ema_model=ema_model,
            scheduler=noise_scheduler,
            train_loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            cfg=cfg,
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

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_loss,
            "config": cfg,
        }
        torch.save(ckpt_payload, os.path.join(cfg.checkpoint_dir, "latest_diffusion.pt"))

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(ckpt_payload, os.path.join(cfg.checkpoint_dir, "best_diffusion.pt"))

        print(f"Epoch [{epoch:03d}/{cfg.num_epochs:03d}] MSE Loss: {avg_loss:.5f} | Best: {best_loss:.5f} | LR: {current_lr:.6f}")

    writer.close()
    print("-" * 70)
    print(f"Diffusion Training completed! Best checkpoint: {os.path.join(cfg.checkpoint_dir, 'best_diffusion.pt')}")


if __name__ == "__main__":
    train_diffusion(default_diffusion_config)
