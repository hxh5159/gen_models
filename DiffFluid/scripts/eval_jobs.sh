#!/usr/bin/env bash
#SBATCH --job-name=diff-fluid-evaluate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00

set -euo pipefail
root="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
python_bin="${PYTHON:-python}"

"$python_bin" "$root/scripts/evaluate.py" --config "$root/conf/diff_fluid.yaml" \
    --checkpoint "${NS_CHECKPOINT:-$root/checkpoints/best.pt}" --num-steps 100 --sampler legacy "$@"
exec "$python_bin" "$root/scripts/evaluate.py" --config "$root/conf/diff_fluid_darcy.yaml" \
    --checkpoint "${DARCY_CHECKPOINT:-$root/checkpoints_darcy/best.pt}" --num-steps 100 --sampler legacy "$@"
