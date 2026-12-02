import os
from dataclasses import dataclass, field
from typing import List
import yaml


@dataclass
class DiffusionConfig:
    """Configuration for DDPM/DDIM diffusion training and sampling."""

    # --- Dataset settings ---
    dataset_name: str = "histopathology"
    kaggle_dataset_slug: str = "rushilprajapati/data-final"
    target_class: str = "Histopathology"
    data_dir: str = "data/histopathology"
    img_size: int = 128
    channels: int = 3
    num_workers: int = 4

    # --- Model Architecture (UNet2D) ---
    base_channels: int = 64
    channel_mults: List[int] = field(default_factory=lambda: [1, 2, 3, 4])
    num_res_blocks: int = 2
    attention_resolutions: List[int] = field(default_factory=lambda: [16, 8])
    dropout: float = 0.1
    time_emb_dim: int = 256

    # --- Diffusion Process ---
    num_timesteps: int = 1000
    schedule: str = "cosine"
    ddim_steps: int = 50
    ddim_eta: float = 0.0

    # --- Training Hyperparameters ---
    batch_size: int = 16
    grad_accum_steps: int = 2
    num_epochs: int = 150
    lr: float = 2e-4
    weight_decay: float = 1e-4
    ema_decay: float = 0.9995
    grad_clip: float = 1.0
    use_amp: bool = True
    scheduler: str = "cosine"

    # --- Logging & Checkpoints ---
    log_dir: str = "runs/histopathology_diffusion"
    checkpoint_dir: str = "checkpoints/diffusion"
    sample_interval_epochs: int = 5
    num_eval_samples: int = 16

    def __post_init__(self):
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)


def load_diffusion_config(yaml_path: str = "diffusion_config.yaml") -> DiffusionConfig:
    """Loads DiffusionConfig from a YAML file, falling back to defaults if missing."""
    if not os.path.exists(yaml_path):
        return DiffusionConfig()

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f) or {}

    dataset = data.get("dataset", {})
    model = data.get("model", {})
    diffusion = data.get("diffusion", {})
    training = data.get("training", {})
    logging_cfg = data.get("logging", {})

    return DiffusionConfig(
        dataset_name=dataset.get("name", "histopathology"),
        kaggle_dataset_slug=dataset.get("kaggle_slug", "rushilprajapati/data-final"),
        target_class=dataset.get("target_class", "Histopathology"),
        data_dir=dataset.get("data_dir", "data/histopathology"),
        img_size=int(dataset.get("img_size", 128)),
        channels=int(dataset.get("channels", 3)),
        num_workers=int(dataset.get("num_workers", 4)),
        base_channels=int(model.get("base_channels", 64)),
        channel_mults=[int(x) for x in model.get("channel_mults", [1, 2, 3, 4])],
        num_res_blocks=int(model.get("num_res_blocks", 2)),
        attention_resolutions=[int(x) for x in model.get("attention_resolutions", [16, 8])],
        dropout=float(model.get("dropout", 0.1)),
        time_emb_dim=int(model.get("time_emb_dim", 256)),
        num_timesteps=int(diffusion.get("num_timesteps", 1000)),
        schedule=diffusion.get("schedule", "cosine"),
        ddim_steps=int(diffusion.get("ddim_steps", 50)),
        ddim_eta=float(diffusion.get("ddim_eta", 0.0)),
        batch_size=int(training.get("batch_size", 16)),
        grad_accum_steps=int(training.get("grad_accum_steps", 2)),
        num_epochs=int(training.get("num_epochs", 150)),
        lr=float(training.get("lr", 2e-4)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
        ema_decay=float(training.get("ema_decay", 0.9995)),
        grad_clip=float(training.get("grad_clip", 1.0)),
        use_amp=bool(training.get("use_amp", True)),
        scheduler=training.get("scheduler", "cosine"),
        log_dir=logging_cfg.get("log_dir", "runs/histopathology_diffusion"),
        checkpoint_dir=logging_cfg.get("checkpoint_dir", "checkpoints/diffusion"),
        sample_interval_epochs=int(logging_cfg.get("sample_interval_epochs", 5)),
        num_eval_samples=int(logging_cfg.get("num_eval_samples", 16)),
    )


default_diffusion_config = load_diffusion_config("diffusion_config.yaml")
