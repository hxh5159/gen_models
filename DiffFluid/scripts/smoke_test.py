"""Exercise the real data, denoising, training, validation and sampling paths on a small model."""

import argparse
import math
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import load_config
from model.dataloaders import build_dataloaders
from model.losses import noise_loss
from model.metrics import relative_l2
from model.runtime import DEFAULT_CONFIG, PROJECT_ROOT, build_model, select_device, set_data_path, set_seed
from scripts.train import run_epoch


def check(name, fn):
    try:
        detail = fn()
    except Exception as exc:
        print(f"[FAIL] {name}: {exc}")
        raise
    print(f"[PASS] {name}: {detail}")


def main(task="ns"):
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = DEFAULT_CONFIG if task == "ns" else PROJECT_ROOT / "conf" / "diff_fluid_darcy.yaml"
    parser.add_argument("--config", type=Path, default=default_config)
    parser.add_argument("--data-path", type=Path, help="override the dataset's .mat or .zip file")
    parser.add_argument("--device", help="PyTorch device, e.g. cpu or cuda:0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if cfg.get("dataset", "ns") != task:
        parser.error(f"--config must select the {task} dataset")
    set_data_path(cfg, args.data_path)
    device = select_device(args.device)
    settings = cfg["training"]
    set_seed(settings.get("seed", 0))
    print(f"dataset={task} smoke device={device}")

    def config_consistency():
        if cfg["model"]["hidden_dim"] < 1 or settings["batch_size"] < 1:
            raise ValueError("Model width and batch size must be positive")
        if cfg["diffusion"]["num_timesteps"] < 1:
            raise ValueError("The diffusion schedule must contain at least one timestep")
        return "config consistent"

    check("config_consistency", config_consistency)
    cfg["model"].update(hidden_dim=64, depth=2, num_heads=4)
    train, validation, test, in_channels, out_channels, stats = build_dataloaders(
        cfg, smoke=True, config_dir=args.config.resolve().parent
    )
    print(f"channels={in_channels}->{out_channels} train batches={len(train)} val={len(validation)} test={len(test)}")
    model = build_model(cfg, in_channels, out_channels, device)

    def run_forward():
        x, y = next(iter(train))
        x, y = x.to(device), y.to(device)
        t = torch.randint(model.scheduler.num_timesteps, (x.shape[0],), device=device)
        prediction, noise = model(x, y, t)
        return prediction, noise, y.shape

    def forward_pass():
        with torch.no_grad():
            prediction, _, target_shape = run_forward()
        if prediction.shape != target_shape or not torch.isfinite(prediction).all():
            raise ValueError(f"Expected finite predictions with shape {target_shape}, got {prediction.shape}")
        return f"shape {tuple(prediction.shape)}"

    def backward_pass():
        prediction, noise, _ = run_forward()
        loss, _, _ = noise_loss(prediction, noise, settings.get("l2_weight", 1.0), settings.get("l1_weight", 0.5))
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
            raise ValueError("Expected finite gradients")
        return f"gradients finite, loss={loss.item():.4f}"

    def train_loop_dry_run():
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings.get("lr", 1e-4))
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        losses = [run_epoch(model, train, cfg, device, "fp32", optimizer, scaler=scaler) for _ in range(2)]
        return f"losses finite, first={losses[0]:.4f} last={losses[-1]:.4f}"

    def validation_loop_dry_run():
        loss = run_epoch(model, validation, cfg, device, "fp32")
        return f"validation loss={loss:.4f}"

    def metric_dry_run():
        model.eval()
        x, y = next(iter(test))
        steps = min(20, model.scheduler.num_timesteps)
        predictions = model.sample(x.to(device), num_steps=steps).cpu()
        predictions = predictions * stats["y_std"] + stats["y_mean"]
        targets = y * stats["y_std"] + stats["y_mean"]
        rel_l2 = relative_l2(predictions, targets)
        if predictions.shape != targets.shape or not math.isfinite(rel_l2):
            raise ValueError("Expected matching prediction and target shapes and finite relative L2")
        return f"relative_l2={rel_l2:.6f} finite"

    check("forward_pass", forward_pass)
    check("backward_pass", backward_pass)
    check("train_loop_dry_run", train_loop_dry_run)
    check("validation_loop_dry_run", validation_loop_dry_run)
    check("l2_error_dry_run", metric_dry_run)
    print(f"=== {task.upper()} SMOKE PASSED ===")


if __name__ == "__main__":
    main()
