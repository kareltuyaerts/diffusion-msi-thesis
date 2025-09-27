#!/bin/bash
#SBATCH --job-name=classify
#SBATCH --account=lp_master_thesis_students_bdm
#SBATCH --clusters=wice
#SBATCH --partition=batch_sapphirerapids
#SBATCH --output=logs/classify_%j.out
#SBATCH --error=logs/classify_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=28000M
#SBATCH --time=2:30:00


source /data/leuven/368/vsc36868/miniconda3/bin/activate
conda activate master # use virt env instead of loading modules, so create conda env with all necessary dependencies 
echo "starting"

mkdir -p logs

python3 -m classification.svm_classification


echo "classification finished"