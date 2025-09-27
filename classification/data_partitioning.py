# run in root as module with: python3 -m classification.data_partitioning

import os
import numpy as np
from classification.patch_utils import patch_extraction_per_dataset, reconstruct_spatial_maps


def load_and_split_data(base_dir='data/preprocessed_output/cohort_output',
                        max_samples_per_class=1000,
                        save_dir='data/splits',
                        seed=42):
    os.makedirs(save_dir, exist_ok=True)
    split_files = {
        'X_train_real': f"{save_dir}/X_train_real.npy",
        'X_test': f"{save_dir}/X_test.npy",
        'y_train_real': f"{save_dir}/y_train_real.npy",
        'y_test': f"{save_dir}/y_test.npy"
    }

    # load existing splits if available
    if all(os.path.exists(path) for path in split_files.values()):
        print("Train/test splits already exist. Skipping regeneration.")
        return

    dataset_names = [
        'DMSI0002_F885naive_LipidNeg_IMZML-001',
        'DMSI0004_F983CPH_LipidNeg_IMZML-002',
        'DMSI0005_F894CPH_LipidNeg_IMZML-008',
        'DMSI0006_FF886naive_LipidNeg_IMZML-005',
        'DMSI0008_F895CPH_LipidNeg_IMZML-004',
        'DMSI0009_F887Naive_LipidNeg_IMZML-006',
        'DMSI0011_F896CPH_LipidNegIMZML-007',
        'DMSI0012_F888Naive_LipidNeg_IMZML-003'
    ]

    print("Loading full patch dataset...")
    nmf_matrix = np.load(os.path.join(base_dir, 'stacked_nmf_matrix.npy'))
    row2grid = np.load(os.path.join(base_dir, 'stacked_row2grid.npy'))

    X, y = patch_extraction_per_dataset(nmf_matrix, row2grid, dataset_names, patch_size=16) # set correct patch size

    # class balance
    class_0_idx = np.where(y == 0)[0]
    class_1_idx = np.where(y == 1)[0]

    np.random.seed(seed)
    np.random.shuffle(class_0_idx)
    np.random.shuffle(class_1_idx)

    samples_per_class = min(len(class_0_idx), len(class_1_idx), max_samples_per_class)
    balanced_idx = np.concatenate([
        class_0_idx[:samples_per_class],
        class_1_idx[:samples_per_class]
    ])
    X_balanced = X[balanced_idx]
    y_balanced = y[balanced_idx]

    # shuffle before split
    shuffle_idx = np.random.permutation(len(y_balanced))
    X_balanced = X_balanced[shuffle_idx]
    y_balanced = y_balanced[shuffle_idx]

    # train/test split
    split_idx = int(0.8 * len(y_balanced))
    X_train_real = X_balanced[:split_idx]
    y_train_real = y_balanced[:split_idx]
    X_test = X_balanced[split_idx:]
    y_test = y_balanced[split_idx:]

    # save
    np.save(split_files['X_train_real'], X_train_real)
    np.save(split_files['y_train_real'], y_train_real)
    np.save(split_files['X_test'], X_test)
    np.save(split_files['y_test'], y_test)

    print(f"Data split complete and saved in '{save_dir}':")
    print(f"  Train set size: {len(y_train_real)}")
    print(f"  Test set size:  {len(y_test)}")
    print(f"  Class dist (train): {np.bincount(y_train_real)}")
    print(f"  Class dist (test):  {np.bincount(y_test)}")

if __name__ == "__main__":
    load_and_split_data()
