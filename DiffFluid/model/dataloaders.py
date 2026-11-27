import torch
from torch.utils.data import DataLoader

from .fno_datasets import NSDataset, DarcyDataset, build_ns_split, build_darcy_split


def build_dataloaders(cfg, smoke=False):
    """Build train/val/test dataloaders for the configured dataset.

    In smoke mode, uses tiny subsets to validate the loop.
    """
    dataset_name = cfg.get("dataset", "ns")
    data_cfg = cfg.get("data", {})
    split_cfg = data_cfg.get("split", {})
    train_n = split_cfg.get("train", 200)
    test_n = split_cfg.get("test", 50)
    val_ratio = split_cfg.get("val_ratio", 0.1)
    seed = split_cfg.get("seed", 0)
    batch_size = cfg.get("training", {}).get("batch_size", 16)

    if smoke:
        train_n = min(train_n, 16)
        test_n = min(test_n, 8)
        batch_size = 4

    if dataset_name == "ns":
        zip_path = data_cfg.get("ns_path")
        total = 1200
        train_idx, val_idx, test_idx = build_ns_split(total, train_n, test_n, val_ratio, seed)
        stats = None
        # compute normalization stats on train subset first
        train_ds = NSDataset(zip_path, train_idx, return_stats=True)
        stats = train_ds.norm_stats
        train_ds = NSDataset(zip_path, train_idx, normalize_stats=stats)
        val_ds = NSDataset(zip_path, val_idx, normalize_stats=stats)
        test_ds = NSDataset(zip_path, test_idx, normalize_stats=stats)
    elif dataset_name == "darcy":
        zip_path = data_cfg.get("darcy_path")
        mat_name = data_cfg.get("darcy_mat", "piececonst_r421_N1024_smooth2.mat")
        target_res = data_cfg.get("darcy_downsample", 85)
        total = 1024
        train_idx, val_idx, test_idx = build_darcy_split(total, train_n, test_n, val_ratio, seed)
        train_ds = DarcyDataset(zip_path, mat_name, train_idx, target_res=target_res, return_stats=True)
        stats = train_ds.norm_stats
        train_ds = DarcyDataset(zip_path, mat_name, train_idx, target_res=target_res, normalize_stats=stats)
        val_ds = DarcyDataset(zip_path, mat_name, val_idx, target_res=target_res, normalize_stats=stats)
        test_ds = DarcyDataset(zip_path, mat_name, test_idx, target_res=target_res, normalize_stats=stats)
    else:
        raise ValueError(f"unknown dataset: {dataset_name}")

    loader_kwargs = {"batch_size": batch_size, "shuffle": True, "num_workers": 2, "drop_last": True}
    val_loader_kwargs = {"batch_size": batch_size, "shuffle": False, "num_workers": 2, "drop_last": False}

    train_loader = DataLoader(train_ds, **loader_kwargs)
    val_loader = DataLoader(val_ds, **val_loader_kwargs)
    test_loader = DataLoader(test_ds, **val_loader_kwargs)

    sample_x, sample_y = train_ds[0]
    in_channels = sample_x.shape[0]
    out_channels = sample_y.shape[0]
    return train_loader, val_loader, test_loader, in_channels, out_channels, stats
