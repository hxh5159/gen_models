import os
import zipfile
import io

import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


def _load_mat_from_zip(zip_path, mat_name):
    """Extract a mat file from a zip and load it via scipy without permanent extraction."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if n.endswith(".mat")]
        target = mat_name if mat_name in names else names[0]
        with zf.open(target) as f:
            data = f.read()
    buf = io.BytesIO(data)
    return sio.loadmat(buf)


class NSDataset(Dataset):
    """FNO Navier-Stokes (vorticity, nu=1e-5) dataset.

    mat fields: u (N, 64, 64, 20) vorticity field over 20 timesteps, a (N, 64, 64).
    Input x = u[:, :, :, :10] (past 10 steps), target y = u[:, :, :, 10:] (future 10 steps).
    """

    def __init__(self, zip_path, indices, normalize_stats=None, return_stats=False):
        data = _load_mat_from_zip(zip_path, "NavierStokes_V1e-5_N1200_T20.mat")
        self.u = np.ascontiguousarray(data["u"].astype(np.float32))  # (N, 64, 64, 20)
        self.x = self.u[:, :, :, :10].transpose(0, 3, 1, 2)  # (N, 10, 64, 64)
        self.y = self.u[:, :, :, 10:].transpose(0, 3, 1, 2)  # (N, 10, 64, 64)
        self.indices = indices

        if return_stats:
            train_x = self.x[self.indices]
            train_y = self.y[self.indices]
            stats = {
                "x_mean": train_x.mean(),
                "x_std": train_x.std() + 1e-8,
                "y_mean": train_y.mean(),
                "y_std": train_y.std() + 1e-8,
            }
            self.norm_stats = stats
        elif normalize_stats is not None:
            self.norm_stats = normalize_stats
        else:
            self.norm_stats = {"x_mean": 0.0, "x_std": 1.0, "y_mean": 0.0, "y_std": 1.0}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        x = (self.x[i] - self.norm_stats["x_mean"]) / self.norm_stats["x_std"]
        y = (self.y[i] - self.norm_stats["y_mean"]) / self.norm_stats["y_std"]
        return torch.from_numpy(x), torch.from_numpy(y)


class DarcyDataset(Dataset):
    """FNO Darcy flow dataset.

    mat fields: coeff (N, 421, 421) uint8 structure coefficient a, sol (N, 421, 421) pressure.
    Input x = coeff, target y = sol; downsampled to darcy_downsample x darcy_downsample.
    """

    def __init__(self, zip_path, mat_name, indices, target_res=85, normalize_stats=None, return_stats=False):
        data = _load_mat_from_zip(zip_path, mat_name)
        self.coeff = data["coeff"].astype(np.float32)  # (N, 421, 421)
        self.sol = data["sol"].astype(np.float32)  # (N, 421, 421)
        self.indices = indices
        self.target_res = target_res

        # downsample via simple average pooling in numpy
        self.coeff_ds = self._downsample(self.coeff)
        self.sol_ds = self._downsample(self.sol)

        if return_stats:
            train_x = self.coeff_ds[self.indices]
            train_y = self.sol_ds[self.indices]
            stats = {
                "x_mean": train_x.mean(),
                "x_std": train_x.std() + 1e-8,
                "y_mean": train_y.mean(),
                "y_std": train_y.std() + 1e-8,
            }
            self.norm_stats = stats
        elif normalize_stats is not None:
            self.norm_stats = normalize_stats
        else:
            self.norm_stats = {"x_mean": 0.0, "x_std": 1.0, "y_mean": 0.0, "y_std": 1.0}

    def _downsample(self, arr):
        """Downsample to target_res using bilinear interpolation (ASSUMPTION)."""
        import torch
        import torch.nn.functional as F

        N, H, W = arr.shape
        if H == self.target_res and W == self.target_res:
            return arr
        t = torch.from_numpy(arr).unsqueeze(1)  # (N, 1, H, W)
        t = F.interpolate(t, size=(self.target_res, self.target_res), mode="bilinear", align_corners=False)
        return t.squeeze(1).numpy()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = self.indices[idx]
        x = (self.coeff_ds[i] - self.norm_stats["x_mean"]) / self.norm_stats["x_std"]
        y = (self.sol_ds[i] - self.norm_stats["y_mean"]) / self.norm_stats["y_std"]
        x = x[None, :, :]
        y = y[None, :, :]
        return torch.from_numpy(x), torch.from_numpy(y)


def build_ns_split(n_total, train_n, test_n, val_ratio=0.1, seed=0):
    """Fixed-order split (FNO convention): first train_n train, next test_n test.
    train further split into train/val by val_ratio."""
    rng = np.random.default_rng(seed)
    train_idx = list(range(train_n))
    val_n = max(1, int(train_n * val_ratio))
    perm = rng.permutation(train_n).tolist()
    val_idx = [train_idx[i] for i in perm[:val_n]]
    train_idx = [train_idx[i] for i in perm[val_n:]]
    test_idx = list(range(train_n, train_n + test_n))
    return train_idx, val_idx, test_idx


def build_darcy_split(n_total, train_n, test_n, val_ratio=0.1, seed=0):
    return build_ns_split(n_total, train_n, test_n, val_ratio, seed)
