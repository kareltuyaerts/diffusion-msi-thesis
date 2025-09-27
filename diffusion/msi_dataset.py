import torch
from torch.utils.data import Dataset
import numpy as np
import os
from patch_utils import patch_extraction_per_dataset
from torchvision import transforms

class MSIDataset(Dataset):
    def __init__(self, base_dir, dataset_names, patch_size=16, max_samples_per_class=1000, transform=None): # patch size 16 div by 4 for UNet
        # data augmentation transforms if specified
        self.transform = transform
        
        patches, labels = patch_extraction_per_dataset(
            nmf_data=np.load(os.path.join(base_dir, 'stacked_nmf_matrix.npy')),
            row2grid=np.load(os.path.join(base_dir, 'stacked_row2grid.npy')),
            dataset_names=dataset_names,
            patch_size=patch_size
        )
        
        # unflatten and normalize
        self.patches = patches.reshape((-1, patch_size, patch_size, 20)).astype(np.float32)
        self.patches = np.transpose(self.patches, (0, 3, 1, 2)) # shape: (N, 20, 15, 15)
        self.labels = labels
        
        # limit samples 
        if max_samples_per_class is not None and len(self.patches) > max_samples_per_class * 2:
            # main class distribution
            class_0_indices = np.where(self.labels == 0)[0][:max_samples_per_class]
            class_1_indices = np.where(self.labels == 1)[0][:max_samples_per_class]
            
            # combine and preserve order
            selected_indices = np.sort(np.concatenate([class_0_indices, class_1_indices]))
            
            self.patches = self.patches[selected_indices]
            self.labels = self.labels[selected_indices]
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        # get data as tensor
        patch = torch.tensor(self.patches[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        # apply transform if it exists
        if self.transform is not None:
            patch = self.transform(patch)
            
        return patch, label