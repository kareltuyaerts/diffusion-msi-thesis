#!/bin/bash
#SBATCH --job-name=exp3
#SBATCH --account=lp_master_thesis_students_bdm
#SBATCH --clusters=wice
#SBATCH --partition=batch_sapphirerapids
#SBATCH --output=logs/exp3_%j.out
#SBATCH --error=logs/exp3_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=28000M
#SBATCH --time=11:30:00


source /data/leuven/368/vsc36868/miniconda3/bin/activate
conda activate master # use virt env instead of loading modules, so create conda env with all necessary dependencies 
echo "starting"

mkdir -p logs

python3 classification/experiment_3.py

echo "classification finished"