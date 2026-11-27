import argparse
import json
import os
import time

import numpy as np
import torch

from models.diffusion import DiffusionScheduler
from models.multi_res_noise import MultiResolutionNoise
from models.dit import DiffFluidModel
from models.losses import noise_loss
from data.dataloaders import build_dataloaders
from utils.config import load_config, prepare_output_dirs


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer, scheduler, cfg, device, epoch):
    model.train()
    total_loss = 0.0
    n_batches = 0
    t_cfg = cfg.get("training", {})
    l2_w = t_cfg.get("l2_weight", 1.0)
    l1_w = t_cfg.get("l1_weight", 0.5)
    num_timesteps = cfg.get("diffusion", {}).get("num_timesteps", 1000)
    grad_clip = t_cfg.get("grad_clip", 1.0)

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        B = x.shape[0]
        t = torch.randint(0, num_timesteps, (B,), device=device)

        noise_pred, noise = model(x, y, t)
        loss, mse, l1 = noise_loss(noise_pred, noise, l2_w, l1_w)

        optimizer.zero_grad()
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, loader, cfg, device):
    model.eval()
    t_cfg = cfg.get("training", {})
    l2_w = t_cfg.get("l2_weight", 1.0)
    l1_w = t_cfg.get("l1_weight", 0.5)
    num_timesteps = cfg.get("diffusion", {}).get("num_timesteps", 1000)
    total_loss = 0.0
    n_batches = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        B = x.shape[0]
        t = torch.randint(0, num_timesteps, (B,), device=device)
        noise_pred, noise = model(x, y, t)
        loss, mse, l1 = noise_loss(noise_pred, noise, l2_w, l1_w)
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/diff_fluid.yaml")
    parser.add_argument("--smoke", action="store_true", help="tiny smoke run")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.config)))
    ckpt_dir, log_dir = prepare_output_dirs(base_dir, cfg)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    t_cfg = cfg.get("training", {})
    seed = t_cfg.get("seed", 0)
    set_seed(seed)

    epochs = args.epochs or t_cfg.get("epochs", 50)
    if args.smoke:
        epochs = 2

    train_loader, val_loader, test_loader, in_channels, out_channels, stats = build_dataloaders(
        cfg, smoke=args.smoke
    )
    print(f"in_channels={in_channels} out_channels={out_channels}")
    print(f"train batches={len(train_loader)} val batches={len(val_loader)}")

    diff_cfg = cfg.get("diffusion", {})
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

    m_cfg = cfg.get("model", {})
    model = DiffFluidModel(
        scheduler,
        multi_res_noise,
        in_channels=in_channels,
        out_channels=out_channels,
        hidden_dim=m_cfg.get("hidden_dim", 384),
        depth=m_cfg.get("depth", 12),
        num_heads=m_cfg.get("num_heads", 6),
        patch_size=m_cfg.get("patch_size", 8),
        mlp_ratio=m_cfg.get("mlp_ratio", 4.0),
        dropout=m_cfg.get("dropout", 0.0),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=t_cfg.get("lr", 1e-4), weight_decay=t_cfg.get("weight_decay", 0.0))
    total_steps = len(train_loader) * epochs
    warmup = t_cfg.get("warmup_steps", 1000)
    sched_type = t_cfg.get("scheduler", "cosine")

    if sched_type == "cosine":
        scheduler_lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
    else:
        scheduler_lr = None

    best_val = float("inf")
    history = []
    for epoch in range(epochs):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler_lr, cfg, device, epoch)
        val_loss = validate(model, val_loader, cfg, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch {epoch}: train_loss={train_loss:.6f} val_loss={val_loss:.6f} time={time.time()-t0:.1f}s")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "cfg": cfg,
                    "stats": stats,
                    "in_channels": in_channels,
                    "out_channels": out_channels,
                },
                os.path.join(ckpt_dir, "best.pt"),
            )

    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epochs - 1,
            "cfg": cfg,
            "stats": stats,
            "in_channels": in_channels,
            "out_channels": out_channels,
        },
        os.path.join(ckpt_dir, "last.pt"),
    )
    with open(os.path.join(log_dir, "train_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    print(f"checkpoints saved to {ckpt_dir}")


if __name__ == "__main__":
    main()
