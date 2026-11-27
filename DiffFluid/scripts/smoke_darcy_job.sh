#!/bin/bash
#SBATCH --partition=hx1hdnormal01
#SBATCH --gres=dcu:1
#SBATCH --job-name=onesci-repro-2403.19154-smoke-darcy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3G
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_darcy_%j.out
#SBATCH --error=logs/smoke_darcy_%j.err

export LD_LIBRARY_PATH=/public/software/compiler/dtk-25.04.2/hip/lib:/public/software/compiler/dtk-25.04.2/lib64:/public/software/compiler/dtk-25.04.2/lib:/public/software/compiler/dtk-25.04.2/dcc/lib:$LD_LIBRARY_PATH
source /public/software/sghpc_sdk/Linux_x86_64/25.6/das/conda/etc/profile.d/conda.sh
conda activate onescience311

cd /public/home/wangqi_scnet/auto_run_system/daemon/diff_fluid
python smoke_test_darcy.py
echo "SMOKE_EXIT=$?"
