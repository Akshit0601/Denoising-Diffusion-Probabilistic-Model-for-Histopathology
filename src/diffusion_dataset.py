import os
from typing import Optional, List
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from diffusion_config import DiffusionConfig, default_diffusion_config
from .download_dataset import (
    VALID_EXTENSIONS,
    ensure_histopathology_dataset,
)


class HistopathologyDataset(Dataset):
    """Unconditional dataset loader for Histopathology images."""

    def __init__(self, root_dir: str, transform: Optional[transforms.Compose] = None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths: List[str] = []

        if os.path.exists(root_dir):
            for root, _, files in os.walk(root_dir):
                for f in files:
                    if f.lower().endswith(VALID_EXTENSIONS):
                        self.image_paths.append(os.path.join(root, f))

        self.image_paths.sort()

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image


def get_diffusion_transforms(img_size: int = 128, channels: int = 3) -> transforms.Compose:
    """Returns image transformations normalizing images to [-1, 1] for diffusion."""
    transform_list = []
    if channels == 1:
        transform_list.append(transforms.Grayscale(num_output_channels=1))
    elif channels == 3:
        transform_list.append(transforms.Lambda(lambda img: img.convert("RGB")))

    transform_list.extend([
        transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5] * channels,
            std=[0.5] * channels,
        ),
    ])
    return transforms.Compose(transform_list)


def get_diffusion_dataloaders(
    cfg: DiffusionConfig = default_diffusion_config,
    batch_size: Optional[int] = None,
    download: bool = True,
) -> DataLoader:
    """Builds DataLoader for unconditional Histopathology diffusion training from `cfg`."""
    if download:
        ensure_histopathology_dataset(cfg)

    transform = get_diffusion_transforms(img_size=cfg.img_size, channels=cfg.channels)
    dataset = HistopathologyDataset(root_dir=cfg.data_dir, transform=transform)
    if len(dataset) == 0:
        raise RuntimeError(
            f"No valid images found in '{cfg.data_dir}'. "
            f"Check Kaggle credentials or run `python -m src.download_dataset`."
        )

    return DataLoader(
        dataset,
        batch_size=batch_size or cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
