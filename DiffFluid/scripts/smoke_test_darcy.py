"""Tier 0 smoke test for Darcy dataset (1-channel 85x85) - verify shape closing."""
import os
import sys

import numpy as np
import torch

from models.diffusion import DiffusionScheduler
from models.multi_res_noise import MultiResolutionNoise
from models.dit import DiffFluidModel
from models.losses import noise_loss
from data.dataloaders import build_dataloaders
from utils.config import load_config
from utils.metrics import relative_l2

BASE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(BASE, "configs", "diff_fluid.yaml")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"smoke device: {device}")
    torch.manual_seed(0)
    np.random.seed(0)

    cfg = load_config(CFG_PATH)
    cfg["dataset"] = "darcy"
    cfg["data"]["split"]["train"] = 16
    cfg["data"]["split"]["test"] = 8
    cfg["model"]["hidden_dim"] = 64
    cfg["model"]["depth"] = 2
    cfg["model"]["num_heads"] = 4
    cfg["model"]["patch_size"] = 5

    diff_cfg = cfg["diffusion"]
    scheduler = DiffusionScheduler(num_timesteps=diff_cfg.get("num_timesteps", 1000)).to(device)
    mr_cfg = diff_cfg.get("multi_res", {})
    multi_res_noise = MultiResolutionNoise(
        num_scales=mr_cfg.get("num_scales", 3),
        alphas=mr_cfg.get("alphas", [0.5, 1.0, 1.5]),
        sigmas=mr_cfg.get("sigmas", [0.1, 0.5, 1.0]),
    )

    train_loader, val_loader, test_loader, in_channels, out_channels, stats = build_dataloaders(
        cfg, smoke=True
    )
    print(f"in_channels={in_channels} out_channels={out_channels}")
    print(f"train batches={len(train_loader)} val={len(val_loader)} test={len(test_loader)}")

    m_cfg = cfg["model"]
    model = DiffFluidModel(
        scheduler, multi_res_noise,
        in_channels=in_channels, out_channels=out_channels,
        hidden_dim=m_cfg.get("hidden_dim", 64),
        depth=m_cfg.get("depth", 2),
        num_heads=m_cfg.get("num_heads", 4),
        patch_size=m_cfg.get("patch_size", 5),
        mlp_ratio=m_cfg.get("mlp_ratio", 4.0),
        dropout=m_cfg.get("dropout", 0.0),
    ).to(device)

    x, y = next(iter(train_loader))
    x, y = x.to(device), y.to(device)
    t = torch.randint(0, scheduler.num_timesteps, (x.shape[0],), device=device)
    noise_pred, noise = model(x, y, t)
    assert noise_pred.shape == y.shape, f"pred {noise_pred.shape} != target {y.shape}"
    assert torch.isfinite(noise_pred).all()
    loss, _, _ = noise_loss(noise_pred, noise)
    loss.backward()
    print(f"[PASS] darcy forward+backward, shape {noise_pred.shape}, loss {loss.item():.4f}")

    # training loop
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    losses = []
    for epoch in range(2):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            tb = torch.randint(0, scheduler.num_timesteps, (xb.shape[0],), device=device)
            pred, nz = model(xb, yb, tb)
            lo, _, _ = noise_loss(pred, nz)
            opt.zero_grad()
            lo.backward()
            opt.step()
            losses.append(lo.item())
    assert all(np.isfinite(losses))
    print(f"[PASS] darcy train loop, first={losses[0]:.4f} last={losses[-1]:.4f}")

    # sample + metric
    model.eval()
    with torch.no_grad():
        xb, yb = next(iter(test_loader))
        xb = xb.to(device)
        y_pred = model.sample(xb, num_steps=20, eta=0.0)
    rel = relative_l2(y_pred.cpu(), yb)
    assert np.isfinite(rel)
    print(f"[PASS] darcy sample+rel_l2={rel:.6f}")

    print("\n=== DARCY SMOKE PASSED ===")
    sys.exit(0)


if __name__ == "__main__":
    main()
