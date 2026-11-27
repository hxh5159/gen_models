from pathlib import Path

from torch.utils.data import DataLoader

from .fno_datasets import (
    DARCY_MAT_NAME,
    DarcyDataset,
    NSDataset,
    build_ns_split,
    load_darcy_fields,
    load_ns_fields,
)


def _dataset_path(data_cfg, key, config_dir):
    value = data_cfg.get(key)
    if not value:
        raise ValueError(f"Set data.{key} to a local .mat or .zip dataset file")
    path = Path(value).expanduser()
    if not path.is_absolute() and config_dir is not None:
        path = Path(config_dir) / path
    return path.resolve()


def build_dataloaders(cfg, smoke=False, *, normalization_stats=None, config_dir=None):
    """Read a dataset once and build loaders with shared train normalization."""
    dataset_name = cfg.get("dataset", "ns")
    data_cfg = cfg.get("data", {})
    split_cfg = data_cfg.get("split", {})
    training_cfg = cfg.get("training", {})
    train_n = split_cfg.get("train", 200)
    test_n = split_cfg.get("test", 50)
    val_ratio = split_cfg.get("val_ratio", 0.1)
    seed = split_cfg.get("seed", data_cfg.get("seed", 0))
    batch_size = training_cfg.get("batch_size", 16)
    num_workers = data_cfg.get("num_workers", 0)

    if smoke:
        train_n = min(train_n, 16)
        test_n = min(test_n, 8)
        batch_size = min(batch_size, 4)

    if train_n < 2 or test_n < 1:
        raise ValueError("The split needs at least two development samples and one test sample")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Batch size must be positive and number of workers must be nonnegative")

    sample_limit = train_n + test_n
    if dataset_name == "ns":
        path = _dataset_path(data_cfg, "ns_path", config_dir)
        fields = load_ns_fields(path, sample_limit=sample_limit)
        dataset_type = NSDataset
        dataset_args = (path,)
    elif dataset_name == "darcy":
        path = _dataset_path(data_cfg, "darcy_path", config_dir)
        mat_name = data_cfg.get("darcy_mat", DARCY_MAT_NAME)
        target_res = data_cfg.get("darcy_downsample", 85)
        fields = load_darcy_fields(path, mat_name, target_res, sample_limit)
        dataset_type = DarcyDataset
        dataset_args = (path, mat_name)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    x, y = fields
    train_idx, val_idx, test_idx = build_ns_split(len(x), train_n, test_n, val_ratio, seed)
    train_ds = dataset_type(
        *dataset_args,
        train_idx,
        normalize_stats=normalization_stats,
        return_stats=normalization_stats is None,
        fields=fields,
    )
    stats = train_ds.norm_stats
    val_ds = dataset_type(*dataset_args, val_idx, normalize_stats=stats, fields=fields)
    test_ds = dataset_type(*dataset_args, test_idx, normalize_stats=stats, fields=fields)

    loader_kwargs = {"batch_size": batch_size, "num_workers": num_workers}
    train_loader = DataLoader(
        train_ds, shuffle=True, drop_last=len(train_ds) >= batch_size, **loader_kwargs
    )
    val_loader = DataLoader(val_ds, **loader_kwargs)
    test_loader = DataLoader(test_ds, **loader_kwargs)

    return train_loader, val_loader, test_loader, x.shape[1], y.shape[1], stats
