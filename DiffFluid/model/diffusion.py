import torch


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

    def to(self, device):
        self.betas = self.betas.to(device)
        self.alphas_cumprod = self.alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(device)
        return self

    def add_noise(self, x0, noise, t):
        """Forward diffusion: add noise according to timestep t (Eq. 2)."""
        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t][:, None, None, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
        return sqrt_alpha_bar * x0 + sqrt_one_minus * noise

    def sample_step(self, x_t, noise_pred, t, eta=0.0, *, previous=None, legacy=False):
        """Take a DDIM step to the selected timestep, or reproduce the upstream step."""
        previous = t - 1 if previous is None or legacy else previous
        alpha_bar_t = self.alphas_cumprod[t]
        alpha_bar_prev = self.alphas_cumprod[previous.clamp_min(0)]
        alpha_bar_prev = torch.where(previous >= 0, alpha_bar_prev, 1.0)

        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)[:, None, None, None]
        sqrt_one_minus_t = torch.sqrt(1.0 - alpha_bar_t)[:, None, None, None]

        x0_pred = (x_t - sqrt_one_minus_t * noise_pred) / sqrt_alpha_bar_t

        variance = (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
        variance = variance * (1.0 - alpha_bar_t / alpha_bar_prev)
        sigma = eta * variance.clamp_min(0).sqrt()
        result = alpha_bar_prev.sqrt()[:, None, None, None] * x0_pred
        if not legacy:
            direction = (1.0 - alpha_bar_prev - sigma.square()).clamp_min(0).sqrt()
            result = result + direction[:, None, None, None] * noise_pred
        if eta > 0 and (not legacy or (previous >= 0).any()):
            result = result + sigma[:, None, None, None] * torch.randn_like(x_t)
        return result
