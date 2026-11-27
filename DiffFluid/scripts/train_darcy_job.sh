#!/bin/bash
#SBATCH --partition=hx1hdnormal01
#SBATCH --gres=dcu:1
#SBATCH --job-name=onesci-repro-2403.19154-train-darcy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_darcy_%j.out
#SBATCH --error=logs/train_darcy_%j.err

export LD_LIBRARY_PATH=/public/software/compiler/dtk-25.04.2/hip/lib:/public/software/compiler/dtk-25.04.2/lib64:/public/software/compiler/dtk-25.04.2/lib:/public/software/compiler/dtk-25.04.2/dcc/lib:$LD_LIBRARY_PATH
source /public/software/sghpc_sdk/Linux_x86_64/25.6/das/conda/etc/profile.d/conda.sh
conda activate onescience311

cd /public/home/wangqi_scnet/auto_run_system/daemon/diff_fluid
python train.py --config configs/diff_fluid_darcy.yaml
echo "TRAIN_DARCY_EXIT=$?"
