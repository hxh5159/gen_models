import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import load_config, prepare_output_dirs
from model.dataloaders import build_dataloaders
from model.losses import noise_loss
from model.runtime import (
    DEFAULT_CONFIG, PROJECT_ROOT, build_model, precision_context, select_device,
    set_data_path, set_seed,
)


def run_epoch(model, loader, cfg, device, precision, optimizer=None, lr_scheduler=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    settings = cfg["training"]
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            t = torch.randint(0, model.scheduler.num_timesteps, (x.shape[0],), device=device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with precision_context(device, precision):
                noise_pred, noise = model(x, y, t)
            loss, _, _ = noise_loss(
                noise_pred.float(), noise, settings.get("l2_weight", 1.0), settings.get("l1_weight", 0.5)
            )
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_clip = settings.get("grad_clip", 1.0)
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if lr_scheduler is not None and scaler.get_scale() >= old_scale:
                    lr_scheduler.step()
            total_loss += loss.detach().item()
    average = total_loss / len(loader)
    if not math.isfinite(average):
        raise RuntimeError("Non-finite loss")
    return average


def save_checkpoint(path, state):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description="Train the OneScience DiffFluid model")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-path", type=Path, help="Override the active dataset's .mat or .zip file")
    parser.add_argument("--run-dir", type=Path, help="Store checkpoints and logs under this directory")
    parser.add_argument("--smoke", action="store_true", help="Use a smaller model and a two-epoch dataset subset")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_data_path(cfg, args.data_path)
    settings = cfg.setdefault("training", {})
    if args.smoke:
        split = cfg.setdefault("data", {}).setdefault("split", {})
        split.update(train=min(split.get("train", 200), 16), test=min(split.get("test", 50), 8))
        settings.update(batch_size=4, epochs=2)
        cfg.setdefault("model", {}).update(hidden_dim=64, depth=2, num_heads=4)
    epochs = settings.get("epochs", 50) if args.epochs is None else args.epochs
    if epochs < 1:
        parser.error("--epochs must be positive")
    settings["epochs"] = epochs

    device = select_device(args.device)
    precision = args.precision or ("fp16" if settings.get("fp16", False) else "fp32")
    settings["precision"] = precision
    set_seed(settings.get("seed", 0))
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    if args.run_dir is not None:
        ckpt_dir, log_dir = args.run_dir / "checkpoints", args.run_dir / "logs"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    else:
        ckpt_dir, log_dir = map(Path, prepare_output_dirs(PROJECT_ROOT, cfg))

    train, val, test, in_channels, out_channels, stats = build_dataloaders(
        cfg, smoke=args.smoke, config_dir=args.config.resolve().parent
    )
    print(
        f"dataset={cfg.get('dataset', 'ns')} device={device} precision={precision} "
        f"channels={in_channels}->{out_channels} "
        f"samples={len(train.dataset)}/{len(val.dataset)}/{len(test.dataset)} "
        f"train_batches={len(train)}",
        flush=True,
    )

    model = build_model(cfg, in_channels, out_channels, device)
    print(f"parameters={sum(p.numel() for p in model.parameters()):,}", flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.get("lr", 1e-4), weight_decay=settings.get("weight_decay", 0.0)
    )
    total_steps = len(train) * epochs
    warmup = min(settings.get("warmup_steps", 0), max(total_steps - 1, 0))
    lr_scheduler = None
    if settings.get("scheduler", "cosine") == "cosine":
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - warmup)
    if warmup:
        start = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / (warmup + 1), total_iters=warmup)
        finish = lr_scheduler or torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [start, finish], milestones=[warmup])
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))

    best_val = float("inf")
    history = []
    for epoch in range(epochs):
        start = time.monotonic()
        train_loss = run_epoch(model, train, cfg, device, precision, optimizer, lr_scheduler, scaler)
        val_loss = run_epoch(model, val, cfg, device, precision)
        elapsed = time.monotonic() - start
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "seconds": elapsed})
        print(
            f"epoch {epoch + 1}/{epochs}: train_loss={train_loss:.6f} "
            f"val_loss={val_loss:.6f} time={elapsed:.1f}s",
            flush=True,
        )
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "cfg": cfg, "stats": stats,
            "in_channels": in_channels, "out_channels": out_channels,
        }
        if val_loss < best_val:
            save_checkpoint(ckpt_dir / "best.pt", state)
            best_val = val_loss
        history_path = log_dir / "train_history.json"
        temporary = history_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(history, indent=2), encoding="utf-8")
        os.replace(temporary, history_path)

    save_checkpoint(ckpt_dir / "last.pt", state)
    print(f"checkpoints saved to {ckpt_dir}", flush=True)


if __name__ == "__main__":
    main()
