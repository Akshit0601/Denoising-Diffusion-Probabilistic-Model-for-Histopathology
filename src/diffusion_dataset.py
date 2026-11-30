import os
from typing import Optional, List, Tuple
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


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


def _get_kaggle_auth_headers_and_auth() -> Tuple[dict, Optional[Tuple[str, str]]]:
    """Retrieves Kaggle authentication headers or basic auth credentials."""
    import json

    home = os.path.expanduser("~")
    creds_path = os.path.join(home, ".kaggle", "credentials.json")
    kaggle_json_path = os.path.join(home, ".kaggle", "kaggle.json")

    if os.path.exists(creds_path):
        try:
            with open(creds_path, "r") as f:
                data = json.load(f)
            if "access_token" in data:
                return {"Authorization": f"Bearer {data['access_token']}"}, None
        except Exception:
            pass

    if os.path.exists(kaggle_json_path):
        try:
            with open(kaggle_json_path, "r") as f:
                data = json.load(f)
            if "username" in data and "key" in data:
                return {}, (data["username"], data["key"])
        except Exception:
            pass

    username = os.environ.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY")
    if username and key:
        return {}, (username, key)

    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}"}, None

    return {}, None


def _matches_target_class(archive_path: str, target_class: Optional[str]) -> bool:
    """Checks whether an archive member path belongs to target_class."""
    if not target_class:
        return True
    parts = [p.lower() for p in archive_path.replace("\\", "/").split("/") if p]
    return target_class.lower() in parts


def download_histopathology_subset(
    data_dir: str = "data/histopathology",
    kaggle_slug: str = "rushilprajapati/data-final",
    target_class: str = "Histopathology",
) -> int:
    """
    Streams the Kaggle dataset archive and extracts only images belonging to
    `target_class` (default: Histopathology) directly to `data_dir`.
    """
    import struct
    import zlib
    import requests
    from tqdm import tqdm

    headers, auth = _get_kaggle_auth_headers_and_auth()
    url = f"https://www.kaggle.com/api/v1/datasets/download/{kaggle_slug}"

    print(f"\n[Data Pipeline] Streaming '{target_class}' images from Kaggle ({kaggle_slug})...")
    resp = requests.get(url, headers=headers, auth=auth, stream=True, allow_redirects=True)
    if resp.status_code != 200:
        raise RuntimeError(f"Kaggle download failed with status {resp.status_code}: {resp.text[:200]}")

    total_archive_bytes = int(resp.headers.get("Content-Length", 0)) or None

    class StreamBuffer:
        def __init__(self, it):
            self.it = it
            self.buf = bytearray()
            self.bytes_read = 0

        def read(self, n: int) -> bytes:
            while len(self.buf) < n:
                try:
                    chunk = next(self.it)
                    self.buf.extend(chunk)
                    self.bytes_read += len(chunk)
                except StopIteration:
                    break
            res = bytes(self.buf[:n])
            del self.buf[:n]
            return res

    sb = StreamBuffer(resp.iter_content(chunk_size=131072))
    os.makedirs(data_dir, exist_ok=True)
    extracted_count = 0

    pbar = tqdm(
        total=total_archive_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=f"Streaming {target_class}",
        leave=True,
    )
    prev_bytes = 0
    try:
        while True:
            sig = sb.read(4)
            if sig != b"PK\x03\x04":
                break

            header = sb.read(26)
            if len(header) < 26:
                break
            (_, _, method, _, _, _, comp_size, uncomp_size, fname_len, extra_len) = struct.unpack(
                "<HHHHHIIIHH", header
            )
            fname = sb.read(fname_len).decode("utf-8", errors="ignore")
            extra = sb.read(extra_len)

            if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF:
                off = 0
                while off + 4 <= len(extra):
                    tag, sz = struct.unpack("<HH", extra[off:off + 4])
                    if tag == 0x0001:
                        uncomp_size, comp_size = struct.unpack("<QQ", extra[off + 4:off + 20])
                        break
                    off += 4 + sz

            comp_data = sb.read(comp_size)

            delta = sb.bytes_read - prev_bytes
            if delta > 0:
                pbar.update(delta)
                prev_bytes = sb.bytes_read

            if not fname.lower().endswith(VALID_EXTENSIONS):
                continue
            if not _matches_target_class(fname, target_class):
                continue

            out_path = os.path.join(data_dir, os.path.basename(fname))
            if os.path.exists(out_path):
                extracted_count += 1
                continue

            decomp = zlib.decompressobj(-15).decompress(comp_data) if method == 8 else comp_data
            with open(out_path, "wb") as f:
                f.write(decomp)

            extracted_count += 1
            pbar.set_postfix({"extracted": extracted_count})
    finally:
        resp.close()
        pbar.close()

    print(f"[Data Pipeline] Extracted {extracted_count} '{target_class}' images into '{data_dir}'.")
    return extracted_count


def ensure_histopathology_dataset(
    data_dir: str = "data/histopathology",
    kaggle_slug: str = "rushilprajapati/data-final",
    target_class: str = "Histopathology",
    min_existing: int = 50,
) -> str:
    """Ensures Histopathology images exist locally in data_dir, downloading if needed."""
    os.makedirs(data_dir, exist_ok=True)

    existing_images = 0
    for _, _, files in os.walk(data_dir):
        for f in files:
            if f.lower().endswith(VALID_EXTENSIONS):
                existing_images += 1
                if existing_images >= min_existing:
                    return data_dir

    download_histopathology_subset(
        data_dir=data_dir,
        kaggle_slug=kaggle_slug,
        target_class=target_class,
    )
    return data_dir


def get_diffusion_dataloaders(
    data_dir: str = "data/histopathology",
    kaggle_slug: str = "rushilprajapati/data-final",
    target_class: str = "Histopathology",
    img_size: int = 128,
    channels: int = 3,
    batch_size: int = 16,
    num_workers: int = 4,
    download: bool = True,
) -> DataLoader:
    """Builds DataLoader for unconditional Histopathology diffusion training."""
    if download:
        ensure_histopathology_dataset(
            data_dir=data_dir,
            kaggle_slug=kaggle_slug,
            target_class=target_class,
        )

    transform = get_diffusion_transforms(img_size=img_size, channels=channels)
    dataset = HistopathologyDataset(root_dir=data_dir, transform=transform)
    if len(dataset) == 0:
        raise RuntimeError(
            f"No valid images found in '{data_dir}'. "
            f"Check Kaggle credentials or place {target_class} images in '{data_dir}'."
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
