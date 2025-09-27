#!/bin/bash
#SBATCH --job-name=sample_diffusion
#SBATCH --account=lp_master_thesis_students_bdm
#SBATCH --clusters=wice
#SBATCH --partition=gpu_h100
#SBATCH --output=logs/sample_diffusion_%j.out
#SBATCH --error=logs/sample_diffusion_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
source /data/leuven/368/vsc36868/miniconda3/bin/activate
conda activate msi # use virt env instead of loading modules, so create conda env with all necessary dependencies
echo "starting"

mkdir -p logs

python3 diffusion/generate_samples.py

echo "generating samples finishes"