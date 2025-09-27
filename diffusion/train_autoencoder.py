# TRAIN AUTOENCODER
import os
from msi_autoencoder import MSI_Autoencoder
from msi_dataset import MSIDataset
import numpy as np
from scipy.linalg import sqrtm
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

# instantiate and train autoencoder
# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model
model = MSI_Autoencoder().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# load real dataset
base_dir = 'data/preprocessed_output/cohort_output'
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
real_data = MSIDataset(base_dir, dataset_names, patch_size=16)

# dataloader
dataloader = DataLoader(real_data, batch_size=64, shuffle=True, drop_last=True)

# training
num_epochs = 30
for epoch in range(num_epochs):
    model.train()
    for batch in dataloader:
        batch = batch.to(device)
        output = model(batch)
        loss = loss_fn(output, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# save encoder
torch.save(model.encoder.state_dict(), f"{os.getcwd()}/results-msi/encoder.pth")