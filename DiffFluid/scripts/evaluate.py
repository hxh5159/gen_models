import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.config import load_config
from model.runtime import PROJECT_ROOT
from scripts.infer import calculate_metrics, predict, prediction_parser


def main():
    parser = prediction_parser("Evaluate physical-space DiffFluid test error")
    parser.add_argument("--predictions-dir", type=Path, help="Reuse saved outputs from infer.py")
    parser.add_argument("--metrics-out", type=Path, help="Destination for the evaluation JSON")
    args = parser.parse_args()
    if args.predictions_dir is None:
        _, _, _, _, metrics = predict(args)
    else:
        path = args.predictions_dir
        predictions = np.load(path / "predictions.npy", allow_pickle=False)
        targets = np.load(path / "targets.npy", allow_pickle=False)
        if predictions.shape != targets.shape or not np.isfinite(predictions).all() or not np.isfinite(targets).all():
            raise ValueError("Prediction and target arrays must match and contain only finite values")
        metadata = path / "metrics.json"
        metrics = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
        metrics.update(calculate_metrics(predictions, targets))

    if args.metrics_out is None:
        cfg = load_config(args.config)
        out = cfg.get("output", {})
        log_dir = PROJECT_ROOT / out.get("log_dir", "logs")
        metrics_path = log_dir / out.get("metrics_file", "metrics.json")
    else:
        metrics_path = args.metrics_out
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"relative L2={metrics['relative_l2']:.6f}, metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
