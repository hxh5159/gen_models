import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from .diffusion import DiffusionScheduler
from .dit import DiffFluidModel
from .multi_res_noise import MultiResolutionNoise


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "conf" / "diff_fluid.yaml"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def select_device(name):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def precision_context(device, precision):
    if precision == "fp32":
        return nullcontext()
    if device.type != "cuda":
        raise ValueError(f"{precision} requires a CUDA device")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def build_model(cfg, in_channels, out_channels, device):
    diffusion_cfg = dict(cfg.get("diffusion", {}))
    noise_cfg = diffusion_cfg.pop("multi_res", {})
    schedule = diffusion_cfg.pop("noise_schedule", "linear")
    if schedule != "linear":
        raise ValueError(f"Unsupported diffusion schedule: {schedule}")
    scheduler = DiffusionScheduler(**diffusion_cfg).to(device)
    return DiffFluidModel(
        scheduler,
        MultiResolutionNoise(**noise_cfg),
        in_channels,
        out_channels,
        **cfg.get("model", {}),
    ).to(device)


def set_data_path(cfg, data_path):
    if data_path is not None:
        dataset = cfg.get("dataset", "ns")
        cfg.setdefault("data", {})[f"{dataset}_path"] = str(Path(data_path).resolve())


def load_checkpoint(path):
    """Load tensor checkpoints with the NumPy scalars used by upstream stats."""
    numpy_core = getattr(np, "_core", None)
    if numpy_core is None:
        numpy_core = np.core
    scalar = numpy_core.multiarray.scalar
    stats_globals = [
        (scalar, "numpy.core.multiarray.scalar"),
        (scalar, "numpy._core.multiarray.scalar"),
        np.dtype,
        type(np.dtype(np.float32)),
        type(np.dtype(np.float64)),
    ]
    with torch.serialization.safe_globals(stats_globals):
        return torch.load(path, map_location="cpu", weights_only=True)
