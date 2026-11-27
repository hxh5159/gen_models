"""Compare Darcy pressure predictions and patch-grid derivative artifacts."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.plot_results import load_fields


def edge_errors(prediction, target, margin):
    """Return interior absolute first-difference error, indexed by edge direction."""
    end = -margin if margin else None
    residual = prediction[:, margin:end, margin:end].astype(np.float64)
    residual -= target[:, margin:end, margin:end]
    return {"x": np.abs(np.diff(residual, axis=2)), "y": np.abs(np.diff(residual, axis=1))}


def lattice_metrics(errors, period, margin):
    """Assign an edge to the seam at phase 0 using its right/bottom cell index."""
    directions = {}
    combined = np.zeros(4, dtype=np.float64)
    for direction, axis in (("x", 2), ("y", 1)):
        edge = np.moveaxis(errors[direction], axis, -1)
        phase = np.arange(margin + 1, margin + 1 + edge.shape[-1]) % period
        is_seam = phase == 0
        at_seam, within_patch = edge[..., is_seam], edge[..., ~is_seam]
        if not at_seam.size or not within_patch.size:
            raise ValueError(f"No seam or within-patch edges for {direction} on period {period}")
        seam_mae, off_seam_mae = float(at_seam.mean()), float(within_patch.mean())
        directions[direction] = {
            "seam_mae": seam_mae,
            "within_patch_mae": off_seam_mae,
            "seam_excess_mae": seam_mae - off_seam_mae,
            "seam_to_within_patch_ratio": seam_mae / off_seam_mae if off_seam_mae else None,
            "all_interior_edges_mae": float(edge.mean()),
            "seam_edge_count": at_seam.size,
            "within_patch_edge_count": within_patch.size,
            "phase_mae": [
                float(edge[..., phase == i].mean()) if np.any(phase == i) else None
                for i in range(period)
            ],
        }
        combined += [at_seam.sum(), at_seam.size, within_patch.sum(), within_patch.size]

    seam_sum, seam_count, within_sum, within_count = combined
    seam_mae = float(seam_sum / seam_count)
    within_patch_mae = float(within_sum / within_count)
    return {
        "period": period,
        **directions,
        "combined": {
            "seam_mae": seam_mae,
            "within_patch_mae": within_patch_mae,
            "seam_excess_mae": seam_mae - within_patch_mae,
            "seam_to_within_patch_ratio": seam_mae / within_patch_mae if within_patch_mae else None,
            "all_interior_edges_mae": float((seam_sum + within_sum) / (seam_count + within_count)),
        },
    }


def sample_relative_l2(predictions, targets):
    target = targets.reshape(len(targets), -1).astype(np.float64)
    residual = predictions.reshape(len(targets), -1).astype(np.float64) - target
    return np.linalg.norm(residual, axis=1) / np.maximum(np.linalg.norm(target, axis=1), 1e-12)


def plot_fields(target, predictions, scores, sample, output):
    labels = ("Baseline 5 × 5", "Patches 3 × 3", "Overlapping output")
    errors = [np.abs(field - target) for field in predictions]
    p_min = min(float(field.min()) for field in (target, *predictions))
    p_max = max(float(field.max()) for field in (target, *predictions))
    if p_min == p_max:
        p_min, p_max = p_min - 1, p_max + 1
    error_max = max(1e-12, *(float(error.max()) for error in errors))

    fig = plt.figure(figsize=(11.2, 6.3), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.1)
    fig.suptitle("Darcy pressure predictions", fontsize=16, fontweight="bold")
    grid = fig.add_gridspec(5, 4, height_ratios=(0.13, 1, 0.045, 1, 0.045))
    subhead = fig.add_subplot(grid[0, :])
    subhead.set_axis_off()
    subhead.text(
        0.5, 0.5, f"Shared test example {sample} selected near the baseline median relative L2",
        ha="center", va="center", fontsize=10,
    )

    titles = ("Ground truth", *(f"{label}\nTest mean relative L2 {score:.4f}" for label, score in zip(labels, scores)))
    for column, (field, title) in enumerate(zip((target, *predictions), titles)):
        ax = fig.add_subplot(grid[1, column])
        pressure = ax.imshow(field, cmap="viridis", vmin=p_min, vmax=p_max, interpolation="nearest", origin="lower")
        ax.set(xticks=[], yticks=[], title=title)
    for column, error in enumerate(errors, start=1):
        ax = fig.add_subplot(grid[3, column])
        absolute_error = ax.imshow(error, cmap="magma", vmin=0, vmax=error_max, interpolation="nearest", origin="lower")
        ax.set(xticks=[], yticks=[], title=f"{labels[column - 1]} error")

    pressure_bar = fig.colorbar(pressure, cax=fig.add_subplot(grid[2, :]), orientation="horizontal")
    error_bar = fig.colorbar(absolute_error, cax=fig.add_subplot(grid[4, 1:]), orientation="horizontal")
    pressure_bar.set_label("Pressure")
    error_bar.set_label("Absolute pressure error")
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def compare(args):
    variants = (
        ("baseline_p5", args.baseline, 5),
        ("patch3", args.patch3, 3),
        ("overlap_p5", args.overlap, 5),
    )
    fields = [load_fields(directory) for _, directory, _ in variants]
    targets = fields[0][1]
    if targets.shape[1] != 1:
        raise ValueError("Darcy arrays must have shape [samples, 1, height, width]")
    if not all(np.array_equal(targets, current_targets) for _, current_targets in fields[1:]):
        raise ValueError("Runs must use identical denormalized targets in the same order")
    if args.margin < 0 or 2 * args.margin + 2 > min(targets.shape[-2:]):
        raise ValueError("Invalid common boundary margin for the target dimensions")

    target = targets[:, 0]
    predictions = [current_predictions[:, 0] for current_predictions, _ in fields]
    case_errors = [sample_relative_l2(pred, target) for pred in predictions]
    median = np.median(case_errors[0])
    sample = int(np.argmin(np.abs(case_errors[0] - median)))
    report = {
        "n_test_samples": len(targets),
        "field_shape": list(targets.shape[1:]),
        "boundary_margin_cells": args.margin,
        "comparison_sample_index": sample,
        "relative_l2_definition": "Mean over cases of the raw-field L2 residual divided by the target L2 norm.",
        "gradient_mae_definition": "Mean absolute error in first differences of physical pressure. All lattice calculations omit the common outer margin.",
        "variants": {},
    }
    for (label, _, period), pred, rel_l2 in zip(variants, predictions, case_errors):
        errors = edge_errors(pred, target, args.margin)
        own = lattice_metrics(errors, period, args.margin)
        fixed = own if period == 5 else lattice_metrics(errors, 5, args.margin)
        report["variants"][label] = {
            "mean_relative_l2": float(rel_l2.mean()),
            "comparison_sample_relative_l2": float(rel_l2[sample]),
            "own_lattice": own,
            "fixed_p5_lattice": fixed,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "patch_boundary_metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot_path = args.output_dir / "patch_boundary_fields.png"
    plot_fields(target[sample], [pred[sample] for pred in predictions], [values.mean() for values in case_errors], sample, plot_path)

    for label, result in report["variants"].items():
        own = result["own_lattice"]["combined"]
        print(f"{label}: relative L2 {result['mean_relative_l2']:.6g}, seam gradient MAE {own['seam_mae']:.6g}, "
              f"within-patch gradient MAE {own['within_patch_mae']:.6g}, all-interior gradient MAE {own['all_interior_edges_mae']:.6g}")
    print(f"Saved {metrics_path} and {plot_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="unmodified patch-5 prediction directory")
    parser.add_argument("--patch3", type=Path, required=True, help="patch-3 prediction directory")
    parser.add_argument("--overlap", type=Path, required=True, help="overlap prediction directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--margin", type=int, default=5, help="omit outer cells from every gradient metric")
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
