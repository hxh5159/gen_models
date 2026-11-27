import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import load_config
from model.dataloaders import build_dataloaders
from model.metrics import relative_l2
from model.runtime import (
    DEFAULT_CONFIG, PROJECT_ROOT, build_model, load_checkpoint, precision_context, select_device,
    set_data_path, set_seed,
)


def prediction_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-path", type=Path, help="Override the active dataset's .mat or .zip file")
    parser.add_argument("--checkpoint", type=Path, help="Path to a saved DiffFluid checkpoint")
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--sampler", choices=("legacy", "ddim"), default="legacy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    return parser


def calculate_metrics(predictions, targets):
    return {
        "relative_l2": relative_l2(torch.from_numpy(predictions), torch.from_numpy(targets)),
        "mse": float(np.square(predictions - targets, dtype=np.float64).mean()),
        "n_test_samples": len(targets),
        "field_shape": list(targets.shape[1:]),
    }


@torch.inference_mode()
def predict(args):
    cfg = load_config(args.config)
    model_dir = PROJECT_ROOT / cfg.get("output", {}).get("checkpoint_dir", "checkpoints")
    checkpoint_path = args.checkpoint or model_dir / "best.pt"
    device = select_device(args.device)
    set_seed(args.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    checkpoint = load_checkpoint(checkpoint_path)
    saved_cfg = deepcopy(checkpoint.get("cfg", cfg))
    dataset = saved_cfg.get("dataset", "ns")
    data_settings = saved_cfg.setdefault("data", {})
    for key in (f"{dataset}_path", "num_workers"):
        if key in cfg.get("data", {}):
            data_settings[key] = cfg["data"][key]
    set_data_path(saved_cfg, args.data_path)
    if args.batch_size is not None:
        saved_cfg.setdefault("training", {})["batch_size"] = args.batch_size
    stats = checkpoint.get("stats")
    _, _, test_loader, in_channels, out_channels, stats = build_dataloaders(
        saved_cfg, normalization_stats=stats, config_dir=args.config.resolve().parent
    )
    if (in_channels, out_channels) != (checkpoint["in_channels"], checkpoint["out_channels"]):
        raise ValueError("Checkpoint channel counts differ from the test data")
    model = build_model(saved_cfg, in_channels, out_channels, device)
    model.load_state_dict(checkpoint["model"])
    epoch = int(checkpoint["epoch"]) + 1 if "epoch" in checkpoint else None
    del checkpoint
    model.eval()

    num_steps = model.scheduler.num_timesteps if args.num_steps is None else args.num_steps
    print(f"dataset={dataset} checkpoint={checkpoint_path.name} device={device} "
          f"sampler={args.sampler} denoise_steps={num_steps}", flush=True)
    preds, targets = [], []
    for index, (x, y) in enumerate(test_loader, start=1):
        with precision_context(device, args.precision):
            result = model.sample(x.to(device), num_steps=num_steps, eta=args.eta, sampler=args.sampler)
        if not torch.isfinite(result).all():
            raise RuntimeError(f"Non-finite samples in test batch {index}")
        preds.append(result.cpu())
        targets.append(y)
        print(f"test batch {index}/{len(test_loader)}", flush=True)

    predictions_norm = torch.cat(preds).numpy()
    targets_norm = torch.cat(targets).numpy()
    predictions = predictions_norm * stats.get("y_std", 1.0) + stats.get("y_mean", 0.0)
    true_field = targets_norm * stats.get("y_std", 1.0) + stats.get("y_mean", 0.0)
    with checkpoint_path.open("rb") as checkpoint_file:
        checkpoint_hash = hashlib.sha256()
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            checkpoint_hash.update(chunk)
    metrics = {
        **calculate_metrics(predictions, true_field),
        "dataset": dataset,
        "num_denoise_steps": num_steps,
        "sampler": args.sampler,
        "eta": args.eta,
        "seed": args.seed,
        "precision": args.precision,
        "checkpoint_epoch": epoch,
        "checkpoint_sha256": checkpoint_hash.hexdigest(),
    }
    return predictions, true_field, predictions_norm, targets_norm, metrics


def main():
    parser = prediction_parser("Generate physical fields on the held-out DiffFluid test set")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    predictions, targets, predictions_norm, targets_norm, metrics = predict(args)
    out_dir = args.out_dir or PROJECT_ROOT / f"outputs_{metrics['dataset']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "predictions.npy", predictions)
    np.save(out_dir / "targets.npy", targets)
    np.save(out_dir / "predictions_normalized.npy", predictions_norm)
    np.save(out_dir / "targets_normalized.npy", targets_norm)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"relative L2={metrics['relative_l2']:.6f}, predictions saved to {out_dir}")


if __name__ == "__main__":
    main()
