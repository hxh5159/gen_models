"""Tier 0 smoke test: forward/backward/train-loop/val-loop/metric/config."""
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

results = {}


def check(name, fn):
    try:
        msg = fn()
        results[name] = {"status": "pass", "detail": msg}
        print(f"[PASS] {name}: {msg}")
    except Exception as e:
        results[name] = {"status": "fail", "detail": str(e)}
        print(f"[FAIL] {name}: {e}")
        raise


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"smoke device: {device}")
    torch.manual_seed(0)
    np.random.seed(0)

    cfg = load_config(CFG_PATH)
    # tiny model for smoke
    cfg["model"]["hidden_dim"] = 64
    cfg["model"]["depth"] = 2
    cfg["model"]["num_heads"] = 4
    cfg["model"]["patch_size"] = 8

    diff_cfg = cfg["diffusion"]
    scheduler = DiffusionScheduler(
        num_timesteps=diff_cfg.get("num_timesteps", 1000),
        beta_start=diff_cfg.get("beta_start", 1e-4),
        beta_end=diff_cfg.get("beta_end", 0.02),
    ).to(device)
    mr_cfg = diff_cfg.get("multi_res", {})
    multi_res_noise = MultiResolutionNoise(
        num_scales=mr_cfg.get("num_scales", 3),
        alphas=mr_cfg.get("alphas", [0.5, 1.0, 1.5]),
        sigmas=mr_cfg.get("sigmas", [0.1, 0.5, 1.0]),
    )

    # build tiny dataloaders (smoke mode: 16 train / 8 test)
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
        patch_size=m_cfg.get("patch_size", 8),
        mlp_ratio=m_cfg.get("mlp_ratio", 4.0),
        dropout=m_cfg.get("dropout", 0.0),
    ).to(device)

    def forward_pass():
        x, y = next(iter(train_loader))
        x, y = x.to(device), y.to(device)
        t = torch.randint(0, scheduler.num_timesteps, (x.shape[0],), device=device)
        noise_pred, noise = model(x, y, t)
        assert noise_pred.shape == y.shape, f"pred {noise_pred.shape} != target {y.shape}"
        assert torch.isfinite(noise_pred).all()
        return f"shape {noise_pred.shape} ok"

    def backward_pass():
        x, y = next(iter(train_loader))
        x, y = x.to(device), y.to(device)
        t = torch.randint(0, scheduler.num_timesteps, (x.shape[0],), device=device)
        noise_pred, noise = model(x, y, t)
        loss, _, _ = noise_loss(noise_pred, noise)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0, "no gradients"
        return f"grad ok, loss={loss.item():.4f}"

    def train_loop_dry_run():
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        losses = []
        for epoch in range(2):
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                t = torch.randint(0, scheduler.num_timesteps, (x.shape[0],), device=device)
                noise_pred, noise = model(x, y, t)
                loss, _, _ = noise_loss(noise_pred, noise)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
        assert all(np.isfinite(losses)), f"non-finite loss: {losses}"
        assert len(losses) > 0
        return f"losses finite, first={losses[0]:.4f} last={losses[-1]:.4f}"

    def validation_loop_dry_run():
        model.eval()
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                t = torch.randint(0, scheduler.num_timesteps, (x.shape[0],), device=device)
                noise_pred, noise = model(x, y, t)
                loss, _, _ = noise_loss(noise_pred, noise)
                assert np.isfinite(loss.item())
        return "val loss finite"

    def metric_dry_run():
        # sample on a small test batch, compute relative l2 on raw fields
        model.eval()
        with torch.no_grad():
            x, y = next(iter(test_loader))
            x = x.to(device)
            y_pred = model.sample(x, num_steps=20, eta=0.0)
        rel = relative_l2(y_pred.cpu(), y)
        assert np.isfinite(rel)
        return f"relative_l2={rel:.6f} finite"

    def config_consistency():
        cfg2 = load_config(CFG_PATH)
        m = cfg2["model"]
        t = cfg2["training"]
        assert m["hidden_dim"] > 0 and t["batch_size"] > 0
        d = cfg2["diffusion"]
        assert d["num_timesteps"] > 0
        return "config consistent"

    check("forward_pass", forward_pass)
    check("backward_pass", backward_pass)
    check("train_loop_dry_run", train_loop_dry_run)
    check("validation_loop_dry_run", validation_loop_dry_run)
    check("l2_error_dry_run", metric_dry_run)
    check("config_consistency", config_consistency)

    print("\n=== SMOKE SUMMARY ===")
    for k, v in results.items():
        print(f"{k}: {v['status']}")
    passed = all(v["status"] == "pass" for v in results.values())
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
