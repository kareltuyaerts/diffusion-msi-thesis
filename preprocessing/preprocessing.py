import sys
from sklearn.decomposition import MiniBatchNMF, NMF
import psutil
import matplotlib.pyplot as plt 
import numpy as np
import os
import gc
# from scipy import sparse

# helper function to check for infinite or out of bounds values
def check_array_bounds(arr, dtype=np.float64, step_name=""):
    if not np.all(np.isfinite(arr)):
        print(f"warning [{step_name}]: array contains non-finite values (nan/inf)")
    max_val = np.finfo(dtype).max 
    if np.any(arr > max_val):
        print(f"warning [{step_name}]: array contains values exceeding max for {dtype} ({max_val})")

# 1. Binning with batches
def binning_matrix(x_correct, x_wrong, values):
    
    index_min = np.argmin(np.abs(x_wrong - x_correct[0]))
    if x_wrong[index_min] > x_correct[0]:
        index_min -= 1
        index_min = np.max([index_min, 0])
    index_max = np.argmin(np.abs(x_wrong - x_correct[-1]))
    if x_wrong[index_min] < x_correct[-1]:
        index_max += 1
        index_max = np.min([index_max, x_wrong.shape[0]])
        
    result = np.zeros((values.shape[0], x_correct.shape[0]), dtype=values.dtype)
    
    values = values[:, index_min: index_max + 1]
    x_wrong = x_wrong[index_min: index_max + 1]
    
    indices = np.searchsorted(x_correct, x_wrong, side='right') - 1
    
    idxs = indices < 0
    if idxs.sum() > 0:
        result[:, 0] = np.dot(values[:, idxs], x_wrong[idxs] - x_correct[0]) / (x_correct[0] - x_correct[1])
    
    idxs = np.logical_and(0 <= indices, indices < x_correct.shape[0] - 1)
    if idxs.sum() > 0:
        temp = indices[idxs]
        shifted = temp + 1
        factor = np.divide(x_wrong[idxs] - x_correct[temp], x_correct[shifted] - x_correct[temp])
        vals = values[:, idxs]
        for i, index in enumerate(temp):
            result[:, index] += vals[:, i] * (1 - factor[i])
            result[:, index + 1] += vals[:, i] * factor[i]
    
    idxs = indices >= x_correct.shape[0] - 1
    if idxs.sum() > 0:
        temp = indices[idxs]
        result[:, -1] += np.dot(values[:, idxs], np.divide(x_wrong[idxs] - x_correct[temp], x_correct[temp] - x_correct[temp - 1]))
        
    return result

# def bin_mz_data(data_matrix, mz_vector, bin_width=0.05, batch_size=1000):
#     # calculate bin edges
#     min_mz, max_mz = mz_vector[0], mz_vector[-1]
#     bin_edges = np.arange(min_mz, max_mz + bin_width, bin_width)
#     bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
#     num_bins = len(bin_centers)
    
#     # Pre-compute bin assignments for each m/z value
#     bin_indices = np.digitize(mz_vector, bin_edges) - 1
#     # Clip to ensure valid indices (digitize can sometimes return out-of-range values)
#     bin_indices = np.clip(bin_indices, 0, num_bins - 1)
    
#     # allocate binned matrix
#     binned_matrix = np.zeros((data_matrix.shape[0], num_bins), dtype=np.float64)
    
#     # process in batches to reduce memory usage
#     for start in range(0, data_matrix.shape[0], batch_size):
#         end = min(start + batch_size, data_matrix.shape[0])
#         batch = data_matrix[start:end]
        
#         print(f"processing batch {start} to {end}")

#         # # extra normalization to handle spikes
#         # batch_sum = np.sum(batch, axis=1, keepdims=True)
#         # batch_sum[batch_sum == 0] = 1
#         # batch = batch / batch_sum
        
#         # # Handle NaN/inf values
#         batch[~np.isfinite(batch)] = 0
        
#         # Vectorized binning using maximum intensity
#         batch_binned = np.zeros((batch.shape[0], num_bins), dtype=np.float64)
        
#         # For each spectrum in the batch (necessary to iterate over spectra)
#         for i, spectrum in enumerate(batch):
#             # Use np.maximum.at for efficient binning by maximum
#             np.maximum.at(batch_binned[i], bin_indices, spectrum)
        
#         binned_matrix[start:end] = batch_binned
        
#         # free mem
#         del batch, batch_binned
#         gc.collect()
    
#     # check final binned matrix
#     check_array_bounds(binned_matrix, np.float64, step_name="binning (max intensity)")
    
#     # Visualize a sample spectrum before and after binning
#     plt.figure(figsize=(10, 5))
#     plt.plot(mz_vector, data_matrix[0], label="Original Spectrum")
#     plt.xlabel("m/z")
#     plt.ylabel("Intensity")
#     plt.legend()
#     plt.title("Original spectrum")
#     plt.savefig(f"original_spectrum.png")
    
#     plt.figure(figsize=(10, 5))
#     plt.plot(bin_centers, binned_matrix[0], label="Binned Spectrum (Max)")
#     plt.xlabel("m/z")
#     plt.ylabel("Intensity")
#     plt.legend()
#     plt.title("Binned spectrum (Maximum Intensity Method)")
#     plt.savefig(f"binned_spectrum.png")

#     print(f"Binning complete. Reduced from {len(mz_vector)} to {num_bins} features")
#     return binned_matrix, bin_centers

# # 2. Truncation, not used anymore
# def truncate_by_mz(matrix, mz_vector, upper_mz=1100):
#     mask = mz_vector <= upper_mz
#     truncated_matrix = matrix[:, mask]
#     truncated_mz = mz_vector[mask]
#     print(f"Truncation stats: min={np.min(truncated_matrix)}, max={np.max(truncated_matrix)}, mean={np.mean(truncated_matrix)}")
#     check_array_bounds(truncated_matrix, np.float64, step_name="truncation") # added check
#     return truncated_matrix, truncated_mz


# 3. TIC Normalization with safety check
def tic_normalization(matrix):
    for i in range(matrix.shape[0]):
        row_sum = np.sum(matrix[i, :])
        # normalize if sum is greater than zero
        if row_sum > 0:
            matrix[i, :] /= row_sum
    
    # check for nan values
    if np.isnan(matrix).any():
        print("Warning: NaN values detected after normalization. Replacing with zeros.")
        matrix = np.nan_to_num(matrix, nan=0.0)
    
    return matrix

# 4. Dimensionality reduction
def apply_nmf(data_matrix, n_comp=20, max_iter=6000):
    # flatten
    if data_matrix.ndim == 3:
        A, B, M = data_matrix.shape
        data_matrix = data_matrix.reshape(A*B, M)

    # check for nan values before NMF
    if np.isnan(data_matrix).any():
        print("Warning: input matrix contains NaN values, replacing with zeros.")
        data_matrix = np.nan_to_num(data_matrix, nan=0.0)
    
    # fit NMF on full dataset
    nmf = NMF(n_components=n_comp, 
              init='random', 
              random_state=42, 
              beta_loss='kullback-leibler', 
              solver='mu', 
              max_iter=6000)
    W = nmf.fit_transform(data_matrix)
    H = nmf.components_
    
    # initial reconstruction
    reconstructed = np.dot(W, H)
    
    # backward elimination for ranking components
    component_ranking = []  # init as empty list
    remaining_indices = list(range(n_comp))

    for rank in range(n_comp):
        errors = []
        for comp in remaining_indices:
            temp_H = H.copy()
            temp_H[comp, :] = 0  # remove one
            residual = np.linalg.norm(data_matrix - np.dot(W, temp_H))  # reconstruction error
            errors.append((comp, residual))

        # ranking
        errors.sort(key=lambda x: x[1], reverse=True)  # sort by highest error
        best_component = errors[0][0]
        component_ranking.append(best_component) 
        remaining_indices.remove(best_component)  # remove best from pool

    return W, H, component_ranking


def main():
    print("STARTING PREPROCESSING SCRIPT")
    
    dataset_names = ['DMSI0002_F885naive_LipidNeg_IMZML-001',
                     'DMSI0004_F983CPH_LipidNeg_IMZML-002',
                     'DMSI0005_F894CPH_LipidNeg_IMZML-008',
                     'DMSI0006_FF886naive_LipidNeg_IMZML-005',
                     'DMSI0008_F895CPH_LipidNeg_IMZML-004',
                     'DMSI0009_F887Naive_LipidNeg_IMZML-006',
                     'DMSI0011_F896CPH_LipidNegIMZML-007',
                     'DMSI0012_F888Naive_LipidNeg_IMZML-003'
                     ]
    
    preprocessed_matrices = []
    preprocessed_row2grids = []
    
    # output directory for cohort preprocessing
    cohort_output_dir = 'data/preprocessed_output/cohort_output'
    os.makedirs(cohort_output_dir, exist_ok=True)

    # preprocess each dataset
    for dmsi in dataset_names:
        base_path = f'data/numpy_results/{dmsi}'
        print(f"Processing dataset: {dmsi}")

        # load data
        data_matrix = np.load(f'{base_path}/{dmsi}_noTIC_matrix.npy')
        row2grid = np.load(f'{base_path}/{dmsi}_row2grid.npy')
        mz_vector = np.load(f'{base_path}/{dmsi}_mz_vector.npy')
        
        data_matrix[data_matrix <= 0] = 0 # set invalid values to 0
        print(f"data set {dmsi}: {data_matrix.shape[0]} pixels")
        

        # different preprocessing steps
        mz = np.arange(600, 1100.05, 0.05) # binning includes truncation step using this mz vector
        binned_data = binning_matrix(mz, mz_vector, data_matrix)
        mz_vector = mz
        print("binned size:", binned_data.shape)

        normalized_data = tic_normalization(binned_data)
        print("normalized size:", normalized_data.shape)
        
        # add label
        full_row2grid = np.column_stack([row2grid, 
                                          np.full(row2grid.shape[0], dataset_names.index(dmsi))])
        
        preprocessed_matrices.append(normalized_data)
        preprocessed_row2grids.append(full_row2grid)
        del data_matrix, binned_data, normalized_data, mz_vector # save space
        gc.collect()

    # stack
    stacked_matrix = np.vstack(preprocessed_matrices)
    print(f"stacked matrix pixels: {stacked_matrix.shape[0]}")
    stacked_row2grid = np.vstack(preprocessed_row2grids)

    # perform NMF on stacked dataset
    n_comp = 20
    nmf_spatial, nmf_spectral, component_ranking = apply_nmf(stacked_matrix, n_comp)
    print(f"final spatial components shape: {nmf_spatial.shape}")

    # save results
    print("saving")
    np.save(os.path.join(cohort_output_dir, 'stacked_nmf_matrix.npy'), nmf_spatial)
    np.save(os.path.join(cohort_output_dir, 'stacked_row2grid.npy'), stacked_row2grid)
    
    print("Preprocessing complete")


if __name__ == "__main__":
    main()