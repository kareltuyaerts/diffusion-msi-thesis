#!/bin/bash
#SBATCH --job-name=fid_check
#SBATCH --account=lp_master_thesis_students_bdm
#SBATCH --clusters=wice
#SBATCH --partition=batch_sapphirerapids
#SBATCH --output=logs/fid_check_%j.out
#SBATCH --error=logs/fid_check%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=28000M
#SBATCH --time=0:30:00
source /data/leuven/368/vsc36868/miniconda3/bin/activate
conda activate msi # use virt env instead of loading modules, so create conda env with all necessary dependencies
echo "starting"

mkdir -p logs

python3 diffusion/fid_check.py

echo "finished FID calculation"