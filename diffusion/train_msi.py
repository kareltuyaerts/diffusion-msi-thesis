import os
import torch
from torch.utils.data import DataLoader
from msi_dataset import MSIDataset
from denoising_diffusion_pytorch import Unet, GaussianDiffusion, Trainer
from torchvision import transforms
from msi_autoencoder import MSI_Autoencoder
from torchvision import transforms
from custom_msi_trainer import MSITrainer
import matplotlib.pyplot as plt
import numpy as np

from models import get_models

# for reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed(42)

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

transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomApply([
        transforms.Lambda(lambda x: torch.rot90(x, dims=(-2, -1)))
    ], p=0.3),
    # add noise for better generalization
    transforms.Lambda(lambda x: x + 0.005 * torch.randn_like(x) if torch.rand(1).item() > 0.8 else x)
])

dataset = MSIDataset(
    base_dir='data/preprocessed_output/cohort_output',
    dataset_names=dataset_names,
    patch_size=16,
    max_samples_per_class=1100,
    transform=None # added 
)

dataloader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)


model, diffusion = get_models()

# custom trainer
results_dir = f'{os.getcwd()}/diffusion/results-msi'
encoder = MSI_Autoencoder().encoder
encoder.load_state_dict(torch.load(f"{os.getcwd()}/diffusion/results-msi/encoder.pth"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
encoder.to(device)
encoder.eval()
trainer = MSITrainer(
    diffusion,
    dataloader=dataloader,
    train_batch_size=64,
    train_lr=1e-4,            # start with high learning rate
    train_num_steps=60000, # reduced according to plot
    lr_scheduler_type='cosine',  
    lr_warmup_steps=1000,       # 1000 steps warmup
    lr_min=5e-6,               # min learning rate
    ema_decay=0.995,
    gradient_accumulate_every=2,
    results_folder=results_dir,
    save_and_sample_every=2000,
    autoencoder_encoder=encoder,  # MSI FID
    calculate_msi_fid=True,       # MSI specific FID
    msi_fid_frequency=2000,       # every 2000 steps
    msi_fid_samples=1000,           
    save_best_and_latest_only=True  # save best and last only
)

trainer.train()


# extra checks

# after training
plots_dir = os.path.join(results_dir, 'plots')

# plot all metrics
loss_file = os.path.join(plots_dir, 'loss_history.npy')
lr_file = os.path.join(plots_dir, 'lr_history.npy')
fid_file = os.path.join(plots_dir, 'msi_fid_history.npy')

if os.path.exists(loss_file) and os.path.exists(lr_file):
    loss_history = np.load(loss_file)
    lr_history = np.load(lr_file)
    
    plt.figure(figsize=(15, 10))
    
    # Loss plot
    plt.subplot(2, 2, 1)
    plt.plot(loss_history)
    plt.title('Complete Training Loss')
    plt.xlabel('Step')
    plt.ylabel('Loss')
    
    # Smoothed loss
    window_size = min(100, len(loss_history) // 10)
    if len(loss_history) > window_size:
        smoothed_loss = np.convolve(loss_history, np.ones(window_size)/window_size, mode='valid')
        plt.plot(range(window_size-1, len(loss_history)), smoothed_loss, 'r-', linewidth=2)
        plt.legend(['Raw Loss', f'Smoothed (window={window_size})'])
    
    # Learning rate plot
    plt.subplot(2, 2, 2)
    plt.plot(lr_history)
    plt.title('Learning Rate Schedule')
    plt.xlabel('Step')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    
    # fid plot, if available
    if os.path.exists(fid_file):
        fid_data = np.load(fid_file)
        steps, fid_scores = fid_data[:, 0], fid_data[:, 1]
        
        plt.subplot(2, 2, 3)
        plt.plot(steps, fid_scores, 'o-')
        plt.title('MSI FID Score Progress')
        plt.xlabel('Step')
        plt.ylabel('FID Score')
        
        # fid trend analysis
        if len(fid_scores) > 2:
            plt.subplot(2, 2, 4)
            # relative change in fid
            fid_changes = np.diff(fid_scores) / fid_scores[:-1] * 100
            plt.bar(steps[1:], fid_changes)
            plt.axhline(y=0, color='r', linestyle='-')
            plt.title('FID relative change (%)')
            plt.xlabel('Step')
            plt.ylabel('% Change')
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'complete_training_analysis.png'))
    plt.close()
    
    print("training analysis finished and saved!")