from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


NS_MAT_NAME = "NavierStokes_V1e-5_N1200_T20.mat"
DARCY_MAT_NAME = "piececonst_r421_N1024_smooth2.mat"


def _load_mat(path, mat_name, variable_names):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.suffix.lower() == ".mat":
        return sio.loadmat(path, variable_names=variable_names)
    if path.suffix.lower() != ".zip":
        raise ValueError(f"Expected a .mat or .zip dataset file: {path}")

    requested = PurePosixPath(mat_name.replace("\\", "/"))
    use_full_path = len(requested.parts) > 1
    expected = requested if use_full_path else requested.name
    with zipfile.ZipFile(path) as archive:
        matches = []
        for member in archive.infolist():
            if member.is_dir():
                continue
            member_path = PurePosixPath(member.filename.replace("\\", "/"))
            candidate = member_path if use_full_path else member_path.name
            if candidate == expected:
                matches.append(member)
        if len(matches) != 1:
            raise ValueError(
                f"Expected one archive member matching {mat_name!r} in {path}, "
                f"found {len(matches)}"
            )
        with archive.open(matches[0]) as stream:
            return sio.loadmat(stream, variable_names=variable_names)


def load_ns_fields(path, sample_limit=None):
    """Read the past and future ten vorticity frames as NCHW float32 fields."""
    data = _load_mat(path, NS_MAT_NAME, ["u"])
    fields = data.get("u")
    if fields is None or fields.ndim != 4 or fields.shape[-1] != 20:
        raise ValueError("Navier-Stokes data must contain u with shape (N, H, W, 20)")
    fields = np.ascontiguousarray(fields[:sample_limit], dtype=np.float32)
    fields = fields.transpose(0, 3, 1, 2)
    return fields[:, :10], fields[:, 10:]


def load_darcy_fields(path, mat_name, target_res=85, sample_limit=None):
    """Read Darcy coefficients and pressure, then resize the selected samples."""
    if target_res < 1:
        raise ValueError("data.darcy_downsample must be positive")
    data = _load_mat(path, mat_name, ["coeff", "sol"])
    coeff, sol = data.get("coeff"), data.get("sol")
    if coeff is None or sol is None or coeff.ndim != 3 or coeff.shape != sol.shape:
        raise ValueError("Darcy data must contain coeff and sol with matching (N, H, W) shapes")

    def resize(field):
        field = np.ascontiguousarray(field[:sample_limit], dtype=np.float32)
        tensor = torch.from_numpy(field).unsqueeze(1)
        if tensor.shape[-2:] != (target_res, target_res):
            tensor = F.interpolate(
                tensor, size=(target_res, target_res), mode="bilinear", align_corners=False
            )
        return tensor.numpy()

    return resize(coeff), resize(sol)


class _FlowFieldDataset(Dataset):
    def __init__(self, fields, indices, normalize_stats, return_stats):
        self.x, self.y = fields
        self.indices = np.asarray(indices, dtype=np.intp)
        if return_stats:
            train_x, train_y = self.x[self.indices], self.y[self.indices]
            normalize_stats = {
                "x_mean": float(train_x.mean()),
                "x_std": float(train_x.std()) + 1e-8,
                "y_mean": float(train_y.mean()),
                "y_std": float(train_y.std()) + 1e-8,
            }
        if normalize_stats is None:
            normalize_stats = {"x_mean": 0.0, "x_std": 1.0, "y_mean": 0.0, "y_std": 1.0}
        self.norm_stats = {
            name: float(normalize_stats[name])
            for name in ("x_mean", "x_std", "y_mean", "y_std")
        }
        if not all(np.isfinite(value) for value in self.norm_stats.values()):
            raise ValueError("Normalization statistics must be finite")
        if self.norm_stats["x_std"] <= 0 or self.norm_stats["y_std"] <= 0:
            raise ValueError("Normalization standard deviations must be positive")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        index = self.indices[idx]
        stats = self.norm_stats
        x = (self.x[index] - stats["x_mean"]) / stats["x_std"]
        y = (self.y[index] - stats["y_mean"]) / stats["y_std"]
        return torch.from_numpy(x), torch.from_numpy(y)


class NSDataset(_FlowFieldDataset):
    """FNO Navier-Stokes input and target, each ten vorticity frames."""

    def __init__(self, zip_path, indices, normalize_stats=None, return_stats=False, *, fields=None):
        if fields is None:
            fields = load_ns_fields(zip_path)
        super().__init__(fields, indices, normalize_stats, return_stats)


class DarcyDataset(_FlowFieldDataset):
    """FNO Darcy flow, one coefficient channel and one pressure channel."""

    def __init__(
        self, zip_path, mat_name, indices, target_res=85, normalize_stats=None, return_stats=False,
        *, fields=None,
    ):
        if fields is None:
            fields = load_darcy_fields(zip_path, mat_name, target_res)
        super().__init__(fields, indices, normalize_stats, return_stats)


def build_ns_split(n_total, train_n, test_n, val_ratio=0.1, seed=0):
    """Reserve consecutive development and test samples, then split development."""
    if train_n < 2 or test_n < 1:
        raise ValueError("The split needs at least two development samples and one test sample")
    if train_n + test_n > n_total:
        raise ValueError(f"Requested {train_n + test_n} samples but the dataset has {n_total}")
    if not 0 <= val_ratio < 1:
        raise ValueError("Validation ratio must be in [0, 1)")

    val_n = max(1, int(train_n * val_ratio))
    permutation = np.random.default_rng(seed).permutation(train_n).tolist()
    return permutation[val_n:], permutation[:val_n], list(range(train_n, train_n + test_n))


def build_darcy_split(n_total, train_n, test_n, val_ratio=0.1, seed=0):
    return build_ns_split(n_total, train_n, test_n, val_ratio, seed)
