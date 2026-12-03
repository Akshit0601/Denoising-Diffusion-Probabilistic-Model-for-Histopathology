# Denoising Diffusion Probabilistic Model for Histopathology

A PyTorch implementation of an unconditional **DDPM / DDIM** diffusion model (`UNet2D` with sinusoidal time embeddings, residual blocks, and self-attention) trained at **128×128 RGB** resolution on the **Histopathology** subset of the Kaggle [Scientific Image Classification Dataset](https://www.kaggle.com/datasets/rushilprajapati/data-final). 

<p align="center">
  <img src="assets/download.png" alt="Sample Generated Images" width="400">
</p>

---

## 1. Environment Setup

### Prerequisites
* Python 3.10+
* NVIDIA GPU with CUDA drivers
* Kaggle account with API credentials (`~/.kaggle/credentials.json`, `~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` / `KAGGLE_KEY`)

### Installation
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Workspace Structure

```
vae_setup/ (branch: diffusion)
├── .gitignore
├── requirements.txt
├── diffusion_config.yaml       # Hyperparameters, UNet & dataset configuration
├── diffusion_config.py         # DiffusionConfig dataclass & YAML loader
├── train_diffusion.py          # AMP + EMA training loop & TensorBoard logging
├── sample_diffusion.py         # DDIM / DDPM sample generation CLI
├── evaluate_diffusion.py       # FID & Inception Score evaluation
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── diffusion_model.py      # UNet2D architecture
│   ├── noise_scheduler.py      # Cosine/Linear NoiseScheduler (DDPM & DDIM)
│   ├── download_dataset.py     # Standalone Kaggle Histopathology downloader
│   └── diffusion_dataset.py    # Histopathology Dataset & DataLoader
│
├── data/histopathology/        # Extracted Histopathology images
├── checkpoints/diffusion/      # latest_diffusion.pt (model + EMA + optimizer state)
├── outputs/                    # Periodic & CLI generated image grids
└── runs/histopathology_diffusion/  # TensorBoard logs
```

---

## 3. Training

Launch training (automatically streams and extracts only the `Histopathology` class from `rushilprajapati/data-final` if `data/histopathology` is not yet populated):
```bash
python train_diffusion.py
```

Resume after an interruption (restores model, EMA, optimizer, LR schedule, AMP scaler and step count):
```bash
python train_diffusion.py --resume                      # uses checkpoints/diffusion/latest_diffusion.pt
python train_diffusion.py --resume path/to/ckpt.pt
```

Monitor training in TensorBoard:
```bash
tensorboard --logdir runs/histopathology_diffusion
```

---

## 4. Sampling & Evaluation

Generate samples using DDIM (default 50 steps) or full DDPM:
```bash
python sample_diffusion.py --n 16 --sampler ddim --steps 50
python sample_diffusion.py --n 16 --sampler ddpm --output-dir outputs/ddpm_samples
```

Evaluate FID and Inception Score against real Histopathology images:
```bash
python evaluate_diffusion.py --num-samples 512 --ddim-steps 50
```

---

## 5. Training Loss

![Training MSE Loss](doc_diffusion/train_loss.png)

