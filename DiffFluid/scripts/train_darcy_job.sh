#!/usr/bin/env bash
#SBATCH --job-name=diff-fluid-darcy-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00

set -euo pipefail
root="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
python_bin="${PYTHON:-python}"

exec "$python_bin" "$root/scripts/train.py" --config "$root/conf/diff_fluid_darcy.yaml" "$@"
