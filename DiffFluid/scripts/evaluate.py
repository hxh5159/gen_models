import argparse
import json
import os

import numpy as np
import torch

from models.diffusion import DiffusionScheduler
from models.multi_res_noise import MultiResolutionNoise
from models.dit import DiffFluidModel
from data.dataloaders import build_dataloaders
from utils.config import load_config, prepare_output_dirs
from utils.metrics import relative_l2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/diff_fluid.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.config)))
    ckpt_dir, log_dir = prepare_output_dirs(base_dir, cfg)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = args.checkpoint or os.path.join(ckpt_dir, "best.pt")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    saved_cfg = ckpt.get("cfg", cfg)
    stats = ckpt.get("stats", {})
    in_channels = ckpt["in_channels"]
    out_channels = ckpt["out_channels"]

    _, _, test_loader, _, _, _ = build_dataloaders(saved_cfg, smoke=False)

    diff_cfg = saved_cfg.get("diffusion", {})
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
    m_cfg = saved_cfg.get("model", {})
    model = DiffFluidModel(
        scheduler, multi_res_noise,
        in_channels=in_channels, out_channels=out_channels,
        hidden_dim=m_cfg.get("hidden_dim", 384),
        depth=m_cfg.get("depth", 12),
        num_heads=m_cfg.get("num_heads", 6),
        patch_size=m_cfg.get("patch_size", 8),
        mlp_ratio=m_cfg.get("mlp_ratio", 4.0),
        dropout=m_cfg.get("dropout", 0.0),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y_pred = model.sample(x, num_steps=args.num_steps, eta=args.eta)
            all_preds.append(y_pred.cpu())
            all_targets.append(y)

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    y_mean = torch.tensor(stats.get("y_mean", 0.0), dtype=torch.float32)
    y_std = torch.tensor(stats.get("y_std", 1.0), dtype=torch.float32)
    preds_raw = preds * y_std + y_mean
    targets_raw = targets * y_std + y_mean

    rel_l2 = relative_l2(preds_raw, targets_raw)
    print(f"relative L2 error on test set: {rel_l2:.6f}")

    metrics = {
        "relative_l2": rel_l2,
        "n_test_samples": int(targets.shape[0]),
        "num_denoise_steps": args.num_steps or saved_cfg.get("diffusion", {}).get("num_timesteps", 1000),
        "dataset": saved_cfg.get("dataset", "ns"),
    }
    metrics_path = os.path.join(log_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
