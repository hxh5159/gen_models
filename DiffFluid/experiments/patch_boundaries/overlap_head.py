"""A tapered output head on the original Darcy token lattice."""

import torch
from torch import nn
from torch.nn import functional as F

from model.runtime import build_model


class OverlapFinalLayer(nn.Module):
    """Predict overlapping tiles and reconstruct the field with normalized Fold."""

    def __init__(self, original):
        super().__init__()
        self.patch_size = original.patch_size
        self.out_channels = original.out_channels
        self.padding = 1
        self.kernel_size = self.patch_size + 2 * self.padding
        self.norm_final = original.norm_final

        # Keep the common model and subsequent training draws on the baseline seed.
        with torch.random.fork_rng(devices=[]):
            self.linear = nn.Linear(
                original.linear.in_features,
                self.kernel_size ** 2 * self.out_channels,
                bias=original.linear.bias is not None,
                dtype=original.linear.weight.dtype,
            )
        # The added ring is newly initialized. Keep the original patch-center weights.
        with torch.no_grad():
            tile_weights = self.linear.weight.view(
                self.kernel_size, self.kernel_size, self.out_channels, -1
            )
            tile_weights[1:-1, 1:-1].copy_(original.linear.weight.view(
                self.patch_size, self.patch_size, self.out_channels, -1
            ))
            if self.linear.bias is not None:
                tile_biases = self.linear.bias.view(
                    self.kernel_size, self.kernel_size, self.out_channels
                )
                tile_biases[1:-1, 1:-1].copy_(original.linear.bias.view(
                    self.patch_size, self.patch_size, self.out_channels
                ))

        taper_1d = torch.ones(self.kernel_size)
        taper_1d[:2] = torch.tensor([1 / 3, 2 / 3])
        taper_1d[-2:] = torch.tensor([2 / 3, 1 / 3])
        self.register_buffer("taper", torch.outer(taper_1d, taper_1d), persistent=False)
        self.register_load_state_dict_pre_hook(self._check_checkpoint)

    def _check_checkpoint(self, module, state_dict, prefix, *args):
        weights = state_dict.get(f"{prefix}linear.weight")
        if weights is not None and weights.shape != self.linear.weight.shape:
            raise RuntimeError("Use a checkpoint trained with the overlapping Darcy output head.")

    def forward(self, tokens, spatial_size, patch_grid):
        batch_size, num_tokens, _ = tokens.shape
        grid_height, grid_width = patch_grid
        height, width = spatial_size
        padded_size = (grid_height * self.patch_size, grid_width * self.patch_size)
        tile_area = self.kernel_size ** 2
        tiles = self.linear(self.norm_final(tokens))
        tiles = tiles.reshape(batch_size, num_tokens, tile_area, self.out_channels)
        tiles = tiles.permute(0, 3, 2, 1).float()
        weights = self.taper.float().reshape(1, 1, tile_area, 1)
        weighted = (tiles * weights).reshape(batch_size, self.out_channels * tile_area, num_tokens)
        fold_args = {
            "output_size": padded_size,
            "kernel_size": self.kernel_size,
            "stride": self.patch_size,
            "padding": self.padding,
        }
        field = F.fold(weighted, **fold_args)
        normalizer = F.fold(weights.reshape(1, tile_area, 1).expand(1, tile_area, num_tokens), **fold_args)
        return (field / normalizer)[..., :height, :width]


def build_overlap_model(cfg, in_channels, out_channels, device):
    """Replace only the final layer, preserving the backbone and diffusion schedule."""
    if cfg.get("dataset") != "darcy" or cfg.get("model", {}).get("patch_size") != 5:
        raise ValueError("The overlap experiment uses Darcy with patch_size=5.")
    model = build_model(cfg, in_channels, out_channels, device)
    model.dit.final_layer = OverlapFinalLayer(model.dit.final_layer).to(device)
    return model
