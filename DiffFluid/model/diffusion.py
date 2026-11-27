import torch
import torch.nn.functional as F


class DiffusionScheduler:
    """DDPM noise scheduler (linear schedule).

    Implements forward noising (Eq. 2 of DiffFluid):
        y_t = sqrt(alpha_bar_t) * y0 + sqrt(1 - alpha_bar_t) * eps
    and the reverse denoising step used at inference.
    """

    def __init__(self, num_timesteps=1000, beta_start=1e-4, beta_end=0.02):
        self.num_timesteps = num_timesteps
        betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        self.betas = betas
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        self.posterior_variance = betas * (1.0 - self.alphas_cumprod) / (1.0 - self.alphas_cumprod + 1e-20)

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        self.sqrt_recip_alphas = self.sqrt_recip_alphas.to(device)
        self.posterior_variance = self.posterior_variance.to(device)
        return self

    def add_noise(self, x0, noise, t):
        """Forward diffusion: add noise according to timestep t (Eq. 2)."""
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_alpha_bar * x0 + sqrt_one_minus * noise

    def sample_step(self, x_t, noise_pred, t, eta=0.0):
        """One reverse denoising step: x_{t-1} from x_t and predicted noise.

        Uses DDIM-style update when eta=0, else stochastic DDPM posterior.
        """
        alpha_bar_t = self.alphas_cumprod[t]
        alpha_bar_prev = self.alphas_cumprod[t - 1] if (t > 0).all() else torch.zeros_like(alpha_bar_t)

        alpha_bar_prev = torch.where(t > 0, alpha_bar_prev, torch.ones_like(alpha_bar_t))
        # clip alpha_bar_prev to avoid numerical issues
        alpha_bar_prev = torch.clamp(alpha_bar_prev, min=1e-12)

        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)[:, None, None, None]
        sqrt_one_minus_t = torch.sqrt(1.0 - alpha_bar_t)[:, None, None, None]

        x0_pred = (x_t - sqrt_one_minus_t * noise_pred) / sqrt_alpha_bar_t

        sqrt_alpha_bar_prev = torch.sqrt(alpha_bar_prev)[:, None, None, None]
        sigma = eta * torch.sqrt(
            (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t) * (1.0 - alpha_bar_t / alpha_bar_prev)
        )[:, None, None, None]
        sigma = torch.nan_to_num(sigma, nan=0.0)

        mean = sqrt_alpha_bar_prev * x0_pred
        if eta > 0 and (t > 0).any():
            noise = torch.randn_like(x_t)
            mean = mean + sigma * noise
        return mean
