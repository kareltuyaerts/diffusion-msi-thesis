# CALCULATE FID SCORE WITH DIFFUSION MODEL SAMPLING
import os
import torch
import numpy as np
from torch.utils.data import DataLoader, Subset
from msi_dataset import MSIDataset
from denoising_diffusion_pytorch import Unet, GaussianDiffusion
from msi_autoencoder import MSI_Autoencoder
from scipy.linalg import sqrtm
from torchvision import transforms
from ema_pytorch import EMA # ema wrapper for fid

from models import get_models

torch.manual_seed(42)
torch.cuda.manual_seed(42)
np.random.seed(42)

# set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# def paths
results_dir = f'{os.getcwd()}/diffusion/results-msi'
best_model_path = f'{results_dir}/best_model.pt'

# check if best model exists
if not os.path.exists(best_model_path):
    print(f"Best model not found at {best_model_path}")
    for file in os.listdir(results_dir):
        if file.endswith('.pt') and 'best' in file:
            best_model_path = os.path.join(results_dir, file)
            print(f"Found best model at: {best_model_path}")
            break

print(f"Loading model from: {best_model_path}")

# fid calculation functions (same as in training)
num_samples = 1000  # set
def calculate_msi_fid_autoencoder(real_dataset, generated_samples, encoder, device='cuda', num_samples=num_samples):
    torch.manual_seed(42)
    np.random.seed(42)
    
    # get random real samples 
    real_indices = np.random.choice(len(real_dataset), size=num_samples, replace=False)
    real_samples = []
    for i in real_indices:
        sample = real_dataset[i]
        real_samples.append(sample[0])

    real_samples = torch.stack(real_samples)
    
    # limit generated samples to match the number of real samples
    gen_samples = generated_samples[:num_samples]
    
    # extract features using encoder
    encoder.eval()
    with torch.no_grad():
        real_features = encoder(real_samples.to(device)).cpu().numpy()
        gen_features = encoder(gen_samples.to(device)).cpu().numpy()
    
    # calculate means and covariances
    mu_real = np.mean(real_features, axis=0)
    sigma_real = np.cov(real_features, rowvar=False)
    
    mu_gen = np.mean(gen_features, axis=0)
    sigma_gen = np.cov(gen_features, rowvar=False)
    
    # compute fid
    diff = mu_real - mu_gen
    covmean = sqrtm(sigma_real @ sigma_gen)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = np.sum(diff**2) + np.trace(sigma_real + sigma_gen - 2*covmean)
    return fid

# get model architecture
model, diffusion = get_models()
# ema wrapper for ddpm
ema = EMA(diffusion, beta=0.995) # as in diffusion model

# load model with EMA weights
state_dict = torch.load(best_model_path, map_location=device)
ema.ema_model.load_state_dict(state_dict)
ema.ema_model.to(device)
ema.ema_model.eval()

# generate samples
print("Generating samples...")
batch_size = 64  # same as training
total_samples = 800  
num_classes = 2

with torch.no_grad():
    samples = []
    for _ in range((total_samples + batch_size - 1) // batch_size):  # ceil
        current_batch_size = min(batch_size, total_samples - len(samples) * batch_size if len(samples) > 0 else total_samples)
        if current_batch_size <= 0:
            break
        classes = torch.cat([
            torch.zeros(current_batch_size // 2, device=device).long(),
            torch.ones(current_batch_size - current_batch_size // 2, device=device).long()
        ])
        sample_batch = ema.ema_model.sample(classes, current_batch_size)
        samples.append(sample_batch)
    
    samples = torch.cat(samples, dim=0)[:total_samples]
    print(f"Successfully generated {samples.shape[0]} samples with shape: {samples.shape}")

# load encoder
encoder = MSI_Autoencoder().encoder
encoder.load_state_dict(torch.load(f"{results_dir}/encoder.pth", map_location=device))
encoder.to(device)
encoder.eval()

# load real dataset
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
base_dir = 'data/preprocessed_output/cohort_output'

real_data = MSIDataset(base_dir, dataset_names, patch_size=16, transform=None)

# calculate fid score, parameters analog to training
print("Calculating FID for best model samples...")
fid_score = calculate_msi_fid_autoencoder(real_data, samples, encoder, device=device, num_samples=num_samples)
print(f"FID Score (Autoencoder) for best model samples: {fid_score}")