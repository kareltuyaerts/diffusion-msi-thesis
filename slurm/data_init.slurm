#!/bin/bash
#SBATCH --job-name=preprocessing
#SBATCH --account=intro_vsc36868
#SBATCH --clusters=wice
#SBATCH --partition=bigmem
#SBATCH --output=logs/preprocess_%j.out
#SBATCH --error=logs/preprocess_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=60
#SBATCH --mem-per-cpu=28000M
#SBATCH --time=15:30:00
source /data/leuven/368/vsc36868/miniconda3/bin/activate
conda activate msi # use virt env instead of loading modules, so create conda env with all necessary dependencies
echo "starting"
# Create necessary directories
mkdir -p data/preprocessed_output
mkdir -p logs

# Process each dataset if not done already
for zipfile in data/zipped_datasets/*.zip; do
    dataset_name=$(basename "$zipfile" .zip) # Extract dataset name
    
    # Clear any previous files in unzipped_datasets to avoid confusion
    rm -f data/unzipped_datasets/*
    
    # Unzip directly to unzipped_datasets
    unzip -q "$zipfile" -d "data/unzipped_datasets"
    
    # Find the .imzML and .ibd files (limiting to the first of each type found)
    imzml_file=$(find "data/unzipped_datasets" -name "*.imzML" | head -1)
    ibd_file=$(find "data/unzipped_datasets" -name "*.ibd" | head -1)
    
    # Ensure files were found
    if [ -n "$imzml_file" ] && [ -n "$ibd_file" ]; then
        # Get the base names of the found files
        imzml_basename=$(basename "$imzml_file")
        ibd_basename=$(basename "$ibd_file")
        
        # Rename only if names don't match what we want
        if [ "$imzml_basename" != "${dataset_name}.imzML" ]; then
            mv "$imzml_file" "data/unzipped_datasets/${dataset_name}.imzML"
        fi
        
        if [ "$ibd_basename" != "${dataset_name}.ibd" ]; then
            mv "$ibd_file" "data/unzipped_datasets/${dataset_name}.ibd"
        fi
        
        # Process with Python script
        python3 preprocessing/imzml_to_py.py "$dataset_name"
        
        # Clean up files after processing
        rm -f "data/unzipped_datasets/${dataset_name}.imzML"
        rm -f "data/unzipped_datasets/${dataset_name}.ibd"
        
        echo "Unzipped and converted $dataset_name"
    else
        echo "ERROR: Could not find .imzML or .ibd file for $dataset_name"
    fi
done

# start preprocessing
python3 preprocessing/preprocessing.py
echo "All datasets processed!"