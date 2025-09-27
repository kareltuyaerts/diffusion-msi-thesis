#!/bin/bash
#SBATCH --job-name=diffusion_training
#SBATCH --account=lp_master_thesis_students_bdm
#SBATCH --clusters=wice
#SBATCH --partition=gpu_h100
#SBATCH --output=logs/diffusion_training_%j.out
#SBATCH --error=logs/diffusion_training_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:30:00
source /data/leuven/368/vsc36868/miniconda3/bin/activate
conda activate msi # use virt env instead of loading modules, so create conda env with all necessary dependencies
echo "starting"

mkdir -p logs

rm -rf diffusion/results-msi/sample-*
rm -rf diffusion/results-msi/model-*

python3 diffusion/train_msi.py

echo "training diffusion model finished"