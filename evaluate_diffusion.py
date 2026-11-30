#!/usr/bin/env python3
"""
Evaluation Script for trained Histopathology Diffusion Model.
Calculates Fréchet Inception Distance (FID) and Inception Score (IS)
comparing DDIM-generated images against real Histopathology dataset images.
"""

import argparse
import os
from typing import Tuple
import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.utils import save_image, make_grid
from tqdm import tqdm

from diffusion_config import default_diffusion_config, DiffusionConfig
from src.diffusion_model import UNet2D
from src.noise_scheduler import NoiseScheduler
from src.diffusion_dataset import get_diffusion_dataloaders


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Converts [-1, 1] normalized images to [0, 1]."""
    return torch.clamp(tensor * 0.5 + 0.5, 0.0, 1.0)


class InceptionFeatureExtractor(nn.Module):
    """Extracts 2048-dim pool3 features (FID) and 1000-dim softmax probs (IS) from Inception-v3."""

    def __init__(self):
        super().__init__()
        weights = models.Inception_V3_Weights.DEFAULT
        inception = models.inception_v3(weights=weights, transform_input=False)
        inception.eval()

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.inception = inception

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-2:] != (299, 299):
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std

        m = self.inception
        x = m.Conv2d_1a_3x3(x)
        x = m.Conv2d_2a_3x3(x)
        x = m.Conv2d_2b_3x3(x)
        x = m.maxpool1(x)
        x = m.Conv2d_3b_1x1(x)
        x = m.Conv2d_4a_3x3(x)
        x = m.maxpool2(x)
        x = m.Mixed_5b(x)
        x = m.Mixed_5c(x)
        x = m.Mixed_5d(x)
        x = m.Mixed_6a(x)
        x = m.Mixed_6b(x)
        x = m.Mixed_6c(x)
        x = m.Mixed_6d(x)
        x = m.Mixed_6e(x)
        x = m.Mixed_7a(x)
        x = m.Mixed_7b(x)
        x = m.Mixed_7c(x)
        x = m.avgpool(x)
        features = torch.flatten(x, 1)
        logits = m.fc(features)
        probs = F.softmax(logits, dim=1)
        return features, probs


def calculate_fid(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    mu_real = np.mean(real_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    mu_fake = np.mean(fake_features, axis=0)
    sigma_fake = np.cov(fake_features, rowvar=False)

    diff = mu_real - mu_fake
    covmean, _ = scipy.linalg.sqrtm(sigma_real.dot(sigma_fake), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma_real + sigma_fake - 2.0 * covmean)
    return float(fid)


def calculate_inception_score(probs: np.ndarray, splits: int = 10) -> Tuple[float, float]:
    n = probs.shape[0]
    splits = min(splits, n)
    split_scores = []
    for k in range(splits):
        part = probs[k * (n // splits): (k + 1) * (n // splits), :]
        py = np.mean(part, axis=0, keepdims=True)
        kl = part * (np.log(part + 1e-10) - np.log(py + 1e-10))
        split_scores.append(np.exp(np.mean(np.sum(kl, axis=1))))
    return float(np.mean(split_scores)), float(np.std(split_scores))


@torch.no_grad()
def evaluate_diffusion(
    ckpt_path: str = "checkpoints/diffusion/best_diffusion.pt",
    num_samples: int = 512,
    ddim_steps: int = 50,
    batch_size: int = 16,
    output_dir: str = "outputs/eval_diffusion",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if not os.path.exists(ckpt_path):
        alt_path = ckpt_path.replace("best_", "latest_")
        if os.path.exists(alt_path):
            ckpt_path = alt_path
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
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
    ).to(device)
    state_key = "ema_state_dict" if "ema_state_dict" in checkpoint else "model_state_dict"
    model.load_state_dict(checkpoint[state_key])
    model.eval()

    scheduler = NoiseScheduler(num_timesteps=cfg.num_timesteps, schedule=cfg.schedule).to(device)
    extractor = InceptionFeatureExtractor().to(device)
    extractor.eval()

    loader = get_diffusion_dataloaders(
        data_dir=cfg.data_dir,
        kaggle_slug=cfg.kaggle_dataset_slug,
        target_class=cfg.target_class,
        img_size=cfg.img_size,
        channels=cfg.channels,
        batch_size=batch_size,
        num_workers=cfg.num_workers,
        download=False,
    )

    real_feats_list = []
    collected_real = 0
    for real_batch in tqdm(loader, desc="Extracting real features"):
        real_disp = denormalize(real_batch.to(device))
        feats, _ = extractor(real_disp)
        real_feats_list.append(feats.cpu().numpy())
        collected_real += real_batch.size(0)
        if collected_real >= num_samples:
            break
    real_feats = np.concatenate(real_feats_list, axis=0)[:num_samples]

    fake_feats_list = []
    fake_probs_list = []
    preview_samples = []
    use_amp = cfg.use_amp and device.type == "cuda"

    remaining = num_samples
    pbar = tqdm(total=num_samples, desc="Generating DDIM samples")
    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        fake = scheduler.sample_ddim(
            model=model,
            shape=(cur_bs, cfg.channels, cfg.img_size, cfg.img_size),
            device=device,
            steps=ddim_steps,
            eta=0.0,
            use_amp=use_amp,
        )
        fake_disp = denormalize(fake)
        if len(preview_samples) < 16:
            preview_samples.append(fake_disp.cpu())
        feats, probs = extractor(fake_disp)
        fake_feats_list.append(feats.cpu().numpy())
        fake_probs_list.append(probs.cpu().numpy())
        remaining -= cur_bs
        pbar.update(cur_bs)
    pbar.close()

    fake_feats = np.concatenate(fake_feats_list, axis=0)
    fake_probs = np.concatenate(fake_probs_list, axis=0)

    fid = calculate_fid(real_feats, fake_feats)
    is_mean, is_std = calculate_inception_score(fake_probs)

    os.makedirs(output_dir, exist_ok=True)
    preview_grid = make_grid(torch.cat(preview_samples, dim=0)[:16], nrow=4, normalize=False)
    save_image(preview_grid, os.path.join(output_dir, "eval_preview_grid.png"))

    print("-" * 50)
    print(f"Evaluation Results ({num_samples} samples, DDIM {ddim_steps} steps):")
    print(f"  FID            : {fid:.4f} (lower is better)")
    print(f"  Inception Score: {is_mean:.4f} +/- {is_std:.4f} (higher is better)")
    print("-" * 50)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Histopathology Diffusion Model (FID & IS)")
    parser.add_argument("--ckpt", type=str, default="checkpoints/diffusion/best_diffusion.pt")
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-dir", type=str, default="outputs/eval_diffusion")
    args = parser.parse_args()

    evaluate_diffusion(
        ckpt_path=args.ckpt,
        num_samples=args.num_samples,
        ddim_steps=args.ddim_steps,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
