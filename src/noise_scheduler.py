import math
from typing import Tuple, Optional
import torch
import torch.nn as nn


def _linear_beta_schedule(num_timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float64)


def _cosine_beta_schedule(num_timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule from Nichol & Dhariwal (Improved DDPM)."""
    steps = num_timesteps + 1
    x = torch.linspace(0, num_timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / num_timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-4, max=0.999)


class NoiseScheduler(nn.Module):
    """
    DDPM / DDIM noise scheduler supporting linear and cosine beta schedules.
    Stores precomputed diffusion constants as non-trainable buffers so `.to(device)` moves them automatically.
    """

    def __init__(self, num_timesteps: int = 1000, schedule: str = "cosine"):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.schedule = schedule

        if schedule == "cosine":
            betas = _cosine_beta_schedule(num_timesteps)
        elif schedule == "linear":
            betas = _linear_beta_schedule(num_timesteps)
        else:
            raise ValueError(f"Unsupported schedule '{schedule}'. Choose 'cosine' or 'linear'.")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]], dim=0)

        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev.float())
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod).float())
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod).float())
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas).float())

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", torch.clamp(posterior_variance, min=1e-20).float())

    @staticmethod
    def _extract(coeff: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
        batch_size = t.shape[0]
        out = coeff.gather(0, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward diffusion: samples x_t given clean x_0 and timestep t."""
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_alpha_bar = self._extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus * noise
        return x_t, noise

    @torch.no_grad()
    def p_sample(self, model: nn.Module, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Single reverse DDPM step: samples x_{t-1} from p_theta(x_{t-1} | x_t)."""
        betas_t = self._extract(self.betas, t, x_t.shape)
        sqrt_one_minus_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        sqrt_recip_alpha_t = self._extract(self.sqrt_recip_alphas, t, x_t.shape)

        pred_noise = model(x_t, t)
        model_mean = sqrt_recip_alpha_t * (x_t - betas_t * pred_noise / sqrt_one_minus_t)

        if (t == 0).all():
            return model_mean

        posterior_var_t = self._extract(self.posterior_variance, t, x_t.shape)
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().reshape(x_t.shape[0], *((1,) * (x_t.ndim - 1)))
        return model_mean + nonzero_mask * torch.sqrt(posterior_var_t) * noise

    @torch.no_grad()
    def sample_ddpm(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        device: torch.device,
        use_amp: bool = False,
    ) -> torch.Tensor:
        """Full T-step DDPM sampling from pure Gaussian noise."""
        model.eval()
        x = torch.randn(shape, device=device)
        batch_size = shape[0]

        for step in reversed(range(self.num_timesteps)):
            t = torch.full((batch_size,), step, device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                x = self.p_sample(model, x, t)
        return torch.clamp(x, -1.0, 1.0)

    @torch.no_grad()
    def sample_ddim(
        self,
        model: nn.Module,
        shape: Tuple[int, int, int, int],
        device: torch.device,
        steps: int = 50,
        eta: float = 0.0,
        use_amp: bool = False,
    ) -> torch.Tensor:
        """Accelerated DDIM sampling over `steps` evenly spaced timesteps."""
        model.eval()
        x = torch.randn(shape, device=device)
        batch_size = shape[0]

        timesteps = torch.linspace(self.num_timesteps - 1, 0, steps, device=device).long()

        for i, step in enumerate(timesteps):
            t = torch.full((batch_size,), step.item(), device=device, dtype=torch.long)
            alpha_bar_t = self.alphas_cumprod[step]
            if i + 1 < len(timesteps):
                alpha_bar_prev = self.alphas_cumprod[timesteps[i + 1]]
            else:
                alpha_bar_prev = torch.tensor(1.0, device=device, dtype=torch.float32)

            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                pred_noise = model(x, t)

            pred_x0 = (x - torch.sqrt(1.0 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
            pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

            sigma = (
                eta
                * torch.sqrt((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))
                * torch.sqrt(1.0 - alpha_bar_t / alpha_bar_prev)
            )
            dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma ** 2, min=0.0)) * pred_noise
            noise = torch.randn_like(x) if (eta > 0.0 and i + 1 < len(timesteps)) else 0.0
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * noise

        return torch.clamp(x, -1.0, 1.0)
