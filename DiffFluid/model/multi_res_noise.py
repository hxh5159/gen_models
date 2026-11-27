import torch
import torch.nn.functional as F


class MultiResolutionNoise:
    """Multi-resolution noise with annealing (Algorithm 1 of DiffFluid).

    - GenerateMultiResolutionNoise: N_multi = sum_i alpha_i * N_i, N_i ~ N(0, sigma_i^2)
    - AnnealingNoise: strength = 1 - t/T, Nannealed = strength * N_multi
    - AdjustResolution: ensure noise matches model resolution
    """

    def __init__(self, num_scales=3, alphas=(0.5, 1.0, 1.5), sigmas=(0.1, 0.5, 1.0)):
        assert len(alphas) == num_scales and len(sigmas) == num_scales
        self.num_scales = num_scales
        self.alphas = list(alphas)
        self.sigmas = list(sigmas)

    def generate_multi_res_noise(self, shape, device):
        """Generate multi-scale Gaussian noise overlaid: N_multi (Algorithm 1, lines 4-9)."""
        N_multi = torch.zeros(shape, dtype=torch.float32, device=device)
        for i in range(self.num_scales):
            Ni = torch.randn(shape, dtype=torch.float32, device=device) * self.sigmas[i]
            N_multi = N_multi + self.alphas[i] * Ni
        return N_multi

    def annealing_noise(self, noise, t, num_timesteps):
        """Apply annealing: strength = 1 - t/T (Algorithm 1, lines 15-18)."""
        strength = 1.0 - (t.float() / num_timesteps)
        strength = strength[:, None, None, None]
        return strength * noise

    def adjust_resolution(self, noise, target_resolution):
        """Adjust noise to required resolution (Algorithm 1, lines 11-14).

        When noise already matches resolution, return as-is.
        """
        if noise.shape[-2:] == target_resolution:
            return noise
        return F.interpolate(noise, size=target_resolution, mode="bilinear", align_corners=False)

    def __call__(self, shape, device, t, num_timesteps, target_resolution=None):
        """Full pipeline: generate -> anneal -> adjust (Algorithm 1, lines 20-23)."""
        N_multi = self.generate_multi_res_noise(shape, device)
        Nannealed = self.annealing_noise(N_multi, t, num_timesteps)
        if target_resolution is not None:
            Nannealed = self.adjust_resolution(Nannealed, target_resolution)
        return Nannealed
