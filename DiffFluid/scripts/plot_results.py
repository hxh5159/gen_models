"""Plot denormalized predictions and test errors written by infer.py."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def load_fields(results_dir):
    predictions = np.load(results_dir / "predictions.npy", allow_pickle=False)
    targets = np.load(results_dir / "targets.npy", allow_pickle=False)
    if predictions.shape != targets.shape or targets.ndim != 4 or not targets.size:
        raise ValueError("Expected matching nonempty [samples, channels, height, width] arrays")
    if not np.isfinite(predictions).all() or not np.isfinite(targets).all():
        raise ValueError("Predictions and targets must contain only finite values")
    return predictions, targets


def plot_results(predictions, targets, task, output, history_path=None, sample=None):
    if task == "darcy" and targets.shape[1] != 1:
        raise ValueError("Darcy output must have one pressure channel")

    targets_2d = targets.reshape(len(targets), -1).astype(np.float64)
    errors_2d = predictions.reshape(len(predictions), -1).astype(np.float64) - targets_2d
    relative_l2 = np.linalg.norm(errors_2d, axis=1) / np.maximum(
        np.linalg.norm(targets_2d, axis=1), 1e-12
    )
    median_l2 = float(np.median(relative_l2))
    median_sample = sample is None
    if median_sample:
        sample = int(np.argmin(np.abs(relative_l2 - median_l2)))
    if not 0 <= sample < len(targets):
        raise ValueError(f"Sample must be between 0 and {len(targets) - 1}")

    channels = np.linspace(0, targets.shape[1] - 1, min(targets.shape[1], 3), dtype=int)
    truth = targets[sample, channels]
    prediction = predictions[sample, channels]
    error = np.abs(prediction - truth)

    if task == "ns":
        title, quantity, palette = "Navier–Stokes", "Vorticity", "RdBu_r"
        field_max = max(float(np.abs(truth).max()), float(np.abs(prediction).max()), 1e-12)
        field_min = -field_max
    else:
        title, quantity, palette = "Darcy flow", "Pressure", "viridis"
        field_min = min(float(truth.min()), float(prediction.min()))
        field_max = max(float(truth.max()), float(prediction.max()))
        if field_max == field_min:
            field_min -= 1.0
            field_max += 1.0

    extra_height = 2.2 if history_path else 0
    fig = plt.figure(figsize=(10, 2.6 * len(channels) + 1.4 + extra_height), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.12, h_pad=0.1)
    fig.suptitle(f"DiffFluid-DDM | {title}", fontsize=18, fontweight="bold")
    row_heights = [0.14] + [1] * len(channels) + [0.06]
    if history_path:
        row_heights.append(0.7)
    grid = fig.add_gridspec(len(row_heights), 3, height_ratios=row_heights)
    summary = fig.add_subplot(grid[0, :])
    summary.set_axis_off()
    summary.text(
        0.5, 0.5,
        f"Test mean relative L2 {relative_l2.mean():.4g} over {len(targets)} samples"
        f"   |   Sample {sample}{' (near median)' if median_sample else ''}"
        f" relative L2 {relative_l2[sample]:.4g}",
        ha="center", va="center", color="#384860", fontsize=10,
    )

    field_kwargs = dict(cmap=palette, vmin=field_min, vmax=field_max)
    error_kwargs = dict(cmap="magma", vmin=0, vmax=max(float(error.max()), 1e-12))
    column_titles = ("Ground truth", "Prediction", "Absolute error")
    for row, channel in enumerate(channels):
        tiles = (truth[row], prediction[row], error[row])
        for column, (tile, kwargs) in enumerate(zip(tiles, (field_kwargs, field_kwargs, error_kwargs))):
            ax = fig.add_subplot(grid[row + 1, column])
            image = ax.imshow(tile, interpolation="nearest", origin="lower", **kwargs)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_color("#b6c0cb")
                spine.set_linewidth(0.5)
            if row == 0:
                ax.set_title(column_titles[column], fontsize=11, fontweight="bold")
            if column == 0 and task == "ns":
                ax.set_ylabel(f"Forecast frame {channel + 1}", fontsize=10)
            if column == 0:
                field_image = image
            if column == 2:
                error_image = image

    field_bar = fig.colorbar(field_image, cax=fig.add_subplot(grid[len(channels) + 1, :2]), orientation="horizontal")
    error_bar = fig.colorbar(error_image, cax=fig.add_subplot(grid[len(channels) + 1, 2]), orientation="horizontal")
    field_bar.set_label(quantity, fontsize=10)
    error_bar.set_label(f"Absolute {quantity.lower()} error", fontsize=10)
    for bar in (field_bar, error_bar):
        bar.locator = MaxNLocator(nbins=5)
        bar.update_ticks()
        bar.ax.tick_params(labelsize=8)
        bar.outline.set_linewidth(0.5)

    if history_path:
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if not history:
            raise ValueError("Training history must contain at least one epoch")
        epochs = np.asarray([row["epoch"] for row in history])
        if epochs[0] == 0:
            epochs = epochs + 1
        train = np.asarray([row["train_loss"] for row in history])
        validation = np.asarray([row["val_loss"] for row in history])
        ax = fig.add_subplot(grid[-1, :])
        marker = "o" if len(epochs) < 6 else None
        ax.plot(epochs, train, color="#126782", marker=marker, label="Training")
        ax.plot(epochs, validation, color="#b25722", marker=marker, label="Validation")
        ax.set(xlabel="Epoch", ylabel="Denoising loss")
        if np.all(train > 0) and np.all(validation > 0):
            ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"Test samples: {len(targets)}, mean relative L2: {relative_l2.mean():.8g}")
    print(f"Sample {sample}{' (closest to median)' if median_sample else ''}: relative L2 {relative_l2[sample]:.8g}")
    print(f"Plot saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("ns", "darcy"), required=True)
    parser.add_argument("--results-dir", type=Path, required=True, help="directory from infer.py")
    parser.add_argument("--output", type=Path, required=True, help="output figure path, e.g. results.png")
    parser.add_argument("--history", type=Path, help="optional train_history.json from train.py")
    parser.add_argument("--sample", type=int, help="zero-based test index, default: closest to median relative L2")
    args = parser.parse_args()
    predictions, targets = load_fields(args.results_dir)
    plot_results(predictions, targets, args.task, args.output, args.history, args.sample)


if __name__ == "__main__":
    main()
