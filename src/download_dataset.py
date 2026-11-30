#!/usr/bin/env python3
"""
Standalone utility to stream and extract the Histopathology subset
from Kaggle's rushilprajapati/data-final dataset using diffusion_config.yaml.

Usage:
    python -m src.download_dataset
"""

import json
import os
import struct
import zlib
from typing import Optional, Tuple

import requests
from tqdm import tqdm

from diffusion_config import DiffusionConfig, default_diffusion_config

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def get_kaggle_auth_headers_and_auth() -> Tuple[dict, Optional[Tuple[str, str]]]:
    """Retrieves Kaggle authentication headers or basic auth credentials."""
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


def download_histopathology_subset(cfg: DiffusionConfig = default_diffusion_config) -> int:
    """
    Streams the Kaggle dataset archive specified in `cfg` and extracts only images
    belonging to `cfg.target_class` directly into `cfg.data_dir`.
    """
    headers, auth = get_kaggle_auth_headers_and_auth()
    url = f"https://www.kaggle.com/api/v1/datasets/download/{cfg.kaggle_dataset_slug}"

    print(f"\n[Data Pipeline] Streaming '{cfg.target_class}' images from Kaggle ({cfg.kaggle_dataset_slug})...")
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
    os.makedirs(cfg.data_dir, exist_ok=True)
    extracted_count = 0

    pbar = tqdm(
        total=total_archive_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=f"Streaming {cfg.target_class}",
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
            if not _matches_target_class(fname, cfg.target_class):
                continue

            out_path = os.path.join(cfg.data_dir, os.path.basename(fname))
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

    print(f"[Data Pipeline] Extracted {extracted_count} '{cfg.target_class}' images into '{cfg.data_dir}'.")
    return extracted_count


def ensure_histopathology_dataset(
    cfg: DiffusionConfig = default_diffusion_config,
    min_existing: int = 50,
    force: bool = False,
) -> str:
    """Ensures Histopathology images exist locally in `cfg.data_dir`, downloading if needed."""
    os.makedirs(cfg.data_dir, exist_ok=True)

    if not force:
        existing_images = 0
        for _, _, files in os.walk(cfg.data_dir):
            for f in files:
                if f.lower().endswith(VALID_EXTENSIONS):
                    existing_images += 1
                    if existing_images >= min_existing:
                        return cfg.data_dir

    download_histopathology_subset(cfg)
    return cfg.data_dir


if __name__ == "__main__":
    ensure_histopathology_dataset(default_diffusion_config)
