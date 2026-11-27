import os
import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(cfg, key, default=None):
    """Resolve a data path from config; no hardcoded env-based fallback."""
    parts = key.split(".")
    node = cfg
    for p in parts:
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def prepare_output_dirs(base_dir, cfg):
    out = cfg.get("output", {})
    ckpt = os.path.join(base_dir, out.get("checkpoint_dir", "checkpoints"))
    logs = os.path.join(base_dir, out.get("log_dir", "logs"))
    os.makedirs(ckpt, exist_ok=True)
    os.makedirs(logs, exist_ok=True)
    return ckpt, logs
