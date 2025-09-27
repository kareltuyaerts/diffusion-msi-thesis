import numpy as np
import os 

def reconstruct_spatial_maps(nmf_data, row2grid, dataset_names):
    """
    reconstruct spatial grid for each dataset by accumulating pixel values
    and then averaging overlapping contributions
    """
    spatial_maps = {}
    # get dataset IDs
    unique_datasets = np.unique(row2grid[:, 2]).astype(int)
    
    # loop over IDs
    for d in unique_datasets:
        indices = np.where(row2grid[:, 2] == d)[0]
        
        coords = row2grid[indices, :2].astype(int)
        nmf_data_d = nmf_data[indices]
        
        # normalize
        x_min, y_min = coords.min(axis=0)
        coords_norm = coords - np.array([x_min, y_min])
        
        # determine dimensions
        x_max, y_max = coords_norm.max(axis=0)
        n_features = nmf_data_d.shape[1]
        grid = np.zeros((x_max + 1, y_max + 1, n_features), dtype=np.float64)
        count = np.zeros((x_max + 1, y_max + 1), dtype=np.int32)
        
        # accumulate pixel values into grid
        for (x, y), val in zip(coords_norm, nmf_data_d):
            grid[x, y, :] += val
            count[x, y] += 1
        
        # average cells that received multiple contributions
        nonzero = count > 0
        # reshape count for proper broadcasting
        grid[nonzero] = grid[nonzero] / count[nonzero][:, None]
        
        # store reconstructed grid using dataset name
        spatial_maps[dataset_names[d]] = grid
        
    return spatial_maps

def patch_extraction_per_dataset(nmf_data, row2grid, dataset_names,
                                 patch_size=16, off_tissue_threshold=0.01):
    # reconstruct spatial maps
    spatial_maps = reconstruct_spatial_maps(nmf_data, row2grid, dataset_names)
    all_patches = []
    all_labels = []
    
    # loop through datasets
    for dataset_name, grid in spatial_maps.items():
        num_patches_dataset = 0
        # extract patches, no overlap
        for i in range(0, grid.shape[0] - patch_size + 1, patch_size):
            for j in range(0, grid.shape[1] - patch_size + 1, patch_size):
                patch = grid[i:i+patch_size, j:j+patch_size, :]
                # skip non-tissue patches
                if np.sum(patch) < off_tissue_threshold:
                    continue
                # label based on name of dataset
                label = 1 if "CPH" in dataset_name else 0
                all_patches.append(patch.flatten())
                all_labels.append(label)
                num_patches_dataset += 1
        print(f"Dataset {dataset_name}: Extracted {num_patches_dataset} patches.")
    
    print(f"Total patches extracted: {len(all_patches)}")
    return np.array(all_patches), np.array(all_labels)