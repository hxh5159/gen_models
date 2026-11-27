"""Route upstream CLI commands to the experimental Darcy output head."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.patch_boundaries.overlap_head import build_overlap_model
from scripts import evaluate, infer, train


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Pass upstream CLI options after train, infer, or evaluate.",
    )
    parser.add_argument("command", choices=("train", "infer", "evaluate"))
    parser.add_argument("upstream_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    required_options = {
        "train": ("--run-dir",),
        "infer": ("--checkpoint", "--out-dir"),
        "evaluate": ("--metrics-out",),
    }
    upstream_args = args.upstream_args
    if "-h" not in upstream_args and "--help" not in upstream_args:
        for option in required_options[args.command]:
            if not any(arg == option or arg.startswith(f"{option}=") for arg in upstream_args):
                parser.error(f"{args.command} requires an explicit {option} for the experiment")

    commands = {"train": train, "infer": infer, "evaluate": evaluate}
    factory_owner = train if args.command == "train" else infer
    with patch.object(factory_owner, "build_model", build_overlap_model):
        with patch.object(sys, "argv", [sys.argv[0], *upstream_args]):
            commands[args.command].main()


if __name__ == "__main__":
    main()
