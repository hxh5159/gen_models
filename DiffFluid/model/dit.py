import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal timestep embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
    )
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class PatchEmbed(nn.Module):
    """Image-style patch embedding: (B, C, H, W) -> (B, num_patches, hidden_dim)."""

    def __init__(self, in_channels, hidden_dim, patch_size, bias=True):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.proj = nn.Conv2d(
            in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size, bias=bias
        )

    def forward(self, x):
        B, C, H, W = x.shape
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        x = self.proj(x)  # (B, hidden, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, hidden)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, dropout=0.0):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DiTBlock(nn.Module):
    """Transformer block with adaLN-Zero (DiT [44]).

    Time condition injected via adaptive layer norm (scale/shift) and zero-init
    residual gates.
    """

    def __init__(self, hidden_dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True, dropout=dropout
        )
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = Mlp(hidden_dim, mlp_hidden, dropout=dropout)

        # adaLN-Zero modulation params (6 per block)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim, bias=True),
        )
        # zero-init the modulation output so blocks start as identity
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, time_emb):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(
            time_emb
        ).chunk(6, dim=-1)

        # attention branch
        norm_x = self.norm1(x) * (1 + scale_msa[:, None, :]) + shift_msa[:, None, :]
        attn_out, _ = self.attn(norm_x, norm_x, norm_x, need_weights=False)
        x = x + gate_msa[:, None, :] * attn_out

        # mlp branch
        norm_x = self.norm2(x) * (1 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        mlp_out = self.mlp(norm_x)
        x = x + gate_mlp[:, None, :] * mlp_out
        return x


class FinalLayer(nn.Module):
    """LayerNorm + Linear + reshape to (B, C_out, H, W)."""

    def __init__(self, hidden_dim, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_dim, patch_size * patch_size * out_channels, bias=True)
        self.patch_size = patch_size
        self.out_channels = out_channels

    def forward(self, x, spatial_size, patch_grid):
        H, W = spatial_size
        Hp, Wp = patch_grid
        p = self.patch_size
        B, num_patches, _ = x.shape
        x = self.norm_final(x)
        x = self.linear(x)  # (B, num_patches, p*p*C_out)
        x = x.reshape(B, Hp, Wp, p, p, self.out_channels)
        x = x.permute(0, 5, 1, 3, 2, 4)  # (B, C_out, Hp, p, Wp, p)
        x = x.reshape(B, self.out_channels, Hp * p, Wp * p)
        # crop back to original H, W (undo padding)
        x = x[:, :, :H, :W]
        return x


class DiT(nn.Module):
    """Diffusion Transformer with adaLN-Zero (paper Section 3.2)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_dim=384,
        depth=12,
        num_heads=6,
        patch_size=8,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size

        self.patch_embed = PatchEmbed(in_channels, hidden_dim, patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024, hidden_dim))
        self.time_embed = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(hidden_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth)
            ]
        )
        self.final_layer = FinalLayer(hidden_dim, patch_size, out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        for block in self.blocks:
            for name, param in block.named_parameters():
                if "adaLN_modulation" in name and "weight" in name and param.ndim >= 2:
                    # already zero-init in block; skip
                    continue
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, s, t):
        """s: (B, Cx+Cy, H, W); t: (B,) diffusion timesteps."""
        B, C, H, W = s.shape
        x = self.patch_embed(s)  # (B, num_patches, hidden)
        num_patches = x.shape[1]
        if num_patches > self.pos_embed.shape[1]:
            raise ValueError(f"num_patches {num_patches} exceeds pos_embed size")
        x = x + self.pos_embed[:, :num_patches, :]

        t_emb = timestep_embedding(t, self.hidden_dim)
        time_emb = self.time_embed(t_emb)

        for block in self.blocks:
            x = block(x, time_emb)

        p = self.patch_size
        Hp = (H + p - 1) // p
        Wp = (W + p - 1) // p
        out = self.final_layer(x, (H, W), (Hp, Wp))  # (B, out_channels, H, W)
        return out


class DiffFluidModel(nn.Module):
    """Conditional DDPM solver: s = concat([noisy_y, x], dim=1) -> DiT -> noise pred."""

    def __init__(self, scheduler, multi_res_noise, in_channels, out_channels, **dit_kwargs):
        super().__init__()
        self.scheduler = scheduler
        self.multi_res_noise = multi_res_noise
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dit = DiT(in_channels=in_channels + out_channels, out_channels=out_channels, **dit_kwargs)

    def forward(self, x, y, t):
        """Training forward: noise prediction from noisy y and condition x.

        x: (B, Cx, H, W) condition; y: (B, Cy, H, W) clean target; t: (B,) timesteps.
        Returns: noise_pred (B, Cy, H, W), noise (B, Cy, H, W)
        """
        noise = self.multi_res_noise(
            y.shape, y.device, t, self.scheduler.num_timesteps, target_resolution=(y.shape[-2], y.shape[-1])
        )
        y_t = self.scheduler.add_noise(y, noise, t)
        s = torch.cat([y_t, x], dim=1)
        noise_pred = self.dit(s, t)
        return noise_pred, noise

    @torch.no_grad()
    def sample(self, x, num_steps=None, eta=0.0, *, sampler="legacy"):
        """Conditional generation: start from standard Gaussian, denoise iteratively.

        x: (B, Cx, H, W); returns (B, Cy, H, W) denoised y.
        """
        num_timesteps = self.scheduler.num_timesteps
        num_steps = num_timesteps if num_steps is None else num_steps
        if not 1 <= num_steps <= num_timesteps:
            raise ValueError(f"num_steps must be between 1 and {num_timesteps}")
        if not 0 <= eta <= 1:
            raise ValueError("eta must be between 0 and 1")
        if sampler not in ("ddim", "legacy"):
            raise ValueError(f"Unknown sampler: {sampler}")
        B, _, H, W = x.shape
        device = x.device
        y = torch.randn(B, self.out_channels, H, W, device=device)

        timesteps = torch.linspace(0, num_timesteps - 1, num_steps, dtype=torch.long).flip(0).tolist()
        if num_steps == 1 and sampler == "ddim":
            timesteps = [num_timesteps - 1]
        for current, previous in zip(timesteps, timesteps[1:] + [-1]):
            t = torch.full((B,), current, dtype=torch.long, device=device)
            t_prev = torch.full_like(t, previous)
            s = torch.cat([y, x], dim=1)
            noise_pred = self.dit(s, t)
            y = self.scheduler.sample_step(
                y, noise_pred.float(), t, eta=eta, previous=t_prev, legacy=sampler == "legacy"
            )
        return y
