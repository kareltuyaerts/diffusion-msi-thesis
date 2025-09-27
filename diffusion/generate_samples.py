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
from sklearn.svm import SVC  # for classifier guidance

from models import get_models

# for reproducibility
torch.manual_seed(42)
torch.cuda.manual_seed(42)
np.random.seed(42)

# set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# def paths
results_dir = f'{os.getcwd()}/diffusion/results-msi'
best_model_path = f'{results_dir}/diffusion/best_model.pt'
output_dir = f'{os.getcwd()}/data/generated_data'
os.makedirs(output_dir, exist_ok=True)
real_data_path = "/lustre1/scratch/368/vsc36868/thesis/data/splits"
real_X_path = os.path.join(real_data_path, "X_train_real.npy")
real_y_path = os.path.join(real_data_path, "y_train_real.npy")

# check if best model exists
if not os.path.exists(best_model_path):
    print(f"Best model not found at {best_model_path}")
    for file in os.listdir(results_dir):
        if file.endswith('.pt') and 'best' in file:
            best_model_path = os.path.join(results_dir, file)
            print(f"Found best model at: {best_model_path}")
            break

print(f"Loading model from: {best_model_path}")

# get model architecture
model, diffusion = get_models()
# ema wrapper for ddpm
ema = EMA(diffusion, beta=0.995) # as in diffusion model

# load EMA model weights
state_dict = torch.load(best_model_path, map_location=device)
ema.ema_model.load_state_dict(state_dict)
ema.ema_model.to(device)
ema.ema_model.eval()

# load real data for classifier guidance
print("Loading real data for classifier guidance...")
X_real = np.load(real_X_path).reshape(1600, -1)  # 1600 real training samples
y_real = np.load(real_y_path)

# train guidance classifier 
print("Training classifier for guidance...")
classifier = SVC(probability=True)
classifier.fit(X_real, y_real)
print("Classifier trained successfully")


def generate_with_classifier_guidance(
    model, 
    class_idx, 
    num_samples, 
    batch_size, 
    classifier,
    device,
    selection_factor=3     # more samples and select the best ones, generate selection_factor * num_samples samples
):
    oversampling = int(selection_factor)  
    total_to_generate = num_samples * oversampling
    all_samples = []
    
    # generate in batches
    for i in range((total_to_generate + batch_size - 1) // batch_size):
        current_batch_size = min(batch_size, total_to_generate - len(all_samples) * batch_size)
        if current_batch_size <= 0:
            break
            
        # class conditioning
        classes = torch.full((current_batch_size,), class_idx, device=device).long()
        
        # generate samples 
        sample_batch = model.sample(classes, current_batch_size)
        all_samples.append(sample_batch.cpu())
    
    # combine all
    all_samples = torch.cat(all_samples, dim=0)[:total_to_generate]
    
    # apply classifier guidance, flatten
    flattened_samples = all_samples.reshape(all_samples.shape[0], -1).numpy()
    
    # predict class probabilities
    class_probs = classifier.predict_proba(flattened_samples)[:, class_idx]
    
    # select most probable samples
    top_indices = np.argsort(class_probs)[-num_samples:]  # Get indices of top samples
    selected_samples = all_samples[top_indices]
    
    print(f"Class {class_idx} - Average probability before selection: {np.mean(class_probs):.4f}")
    print(f"Class {class_idx} - Average probability after selection: {np.mean(class_probs[top_indices]):.4f}")
    
    return selected_samples

    

def generate_without_classifier_guidance(
    model, 
    class_idx, 
    num_samples, 
    batch_size, 
    device
):
    all_samples = []

    for i in range((num_samples + batch_size - 1) // batch_size):
        current_batch_size = min(batch_size, num_samples - len(all_samples) * batch_size)
        if current_batch_size <= 0:
            break
        classes = torch.full((current_batch_size,), class_idx, device=device).long()
        sample_batch = model.sample(classes, current_batch_size)
        all_samples.append(sample_batch.cpu())

    all_samples = torch.cat(all_samples, dim=0)[:num_samples]
    # flatten to match guided saving
    flattened_samples = all_samples.reshape(all_samples.shape[0], -1)

    return flattened_samples


print("Generating synthetic samples with classifier guidance...")
num_classes = 2
samples_per_class = 800  
batch_size = 64  
selection_factor = 2.5  # determines guidance strength
boundary_ratio = 0.7 

all_samples = []
all_labels = []

# generate samples for each class (with guidance)
for class_idx in range(num_classes):
    print(f"Generating samples for class {class_idx} with guidance...")
    
    # generation with classifier guidance
    class_samples = generate_with_classifier_guidance(
        model=ema.ema_model,
        class_idx=class_idx,
        num_samples=samples_per_class,
        batch_size=batch_size,
        classifier=classifier,
        device=device,
        selection_factor=selection_factor
    )

    # generation without classifier guidance
    # class_samples = generate_without_classifier_guidance(
    #     model=ema.ema_model,
    #     class_idx=class_idx,
    #     num_samples=samples_per_class,
    #     batch_size=batch_size,
    #     device=device
    # )
    
    class_labels = torch.full((class_samples.shape[0],), class_idx)
    
    all_samples.append(class_samples)
    all_labels.append(class_labels)
    
    print(f"Successfully generated {class_samples.shape[0]} samples for class {class_idx}")

# combine all samples and labels
X_synthetic = torch.cat(all_samples, dim=0)
y_synthetic = torch.cat(all_labels, dim=0)

print(f"Total generated: {X_synthetic.shape[0]} samples with shape {X_synthetic.shape[1:]}")
print(f"Class distribution: {torch.bincount(y_synthetic)}")

# save synthetic data
print(f"Saving synthetic samples to {output_dir}...")
np.save(f"{output_dir}/X_synthetic_guided.npy", X_synthetic.cpu().numpy())
np.save(f"{output_dir}/y_synthetic_guided.npy", y_synthetic.cpu().numpy())

print(f"Saved {X_synthetic.shape[0]} synthetic samples and labels with classifier guidance")

# stats
print("\nStatistics of synthetic data:")
class_counts = torch.bincount(y_synthetic)
for class_idx in range(num_classes):
    print(f"Class {class_idx}: {class_counts[class_idx]} samples")

# tensor stats per class
for class_idx in range(num_classes):
    class_mask = y_synthetic == class_idx
    class_data = X_synthetic[class_mask]
    print(f"\nClass {class_idx} statistics:")
    print(f"  Mean: {class_data.mean().item():.4f}")
    print(f"  Std: {class_data.std().item():.4f}")
    print(f"  Min: {class_data.min().item():.4f}")
    print(f"  Max: {class_data.max().item():.4f}")

# evaluate class separation (generated data)
print("\nEvaluating class separation in generated data...")
# flatten data for classifier
X_synthetic_flat = X_synthetic.reshape(X_synthetic.shape[0], -1).numpy()

# split for evaluation (70/30 train/test)
n_samples = X_synthetic_flat.shape[0]
n_train = int(0.7 * n_samples)
indices = np.random.permutation(n_samples)
train_idx, test_idx = indices[:n_train], indices[n_train:]

X_train_syn = X_synthetic_flat[train_idx]
y_train_syn = y_synthetic[train_idx].numpy()
X_test_syn = X_synthetic_flat[test_idx]
y_test_syn = y_synthetic[test_idx].numpy()

# train classifier on synthetic data
eval_clf = SVC()
eval_clf.fit(X_train_syn, y_train_syn)
syn_score = eval_clf.score(X_test_syn, y_test_syn)
print(f"Synthetic data classification score: {syn_score:.4f}")

# train on synthetic, test on real
real_score = eval_clf.score(X_real, y_real)
print(f"Train on synthetic, test on real score: {real_score:.4f}")

# train on real, test on synthetic
real_clf = SVC()
real_clf.fit(X_real, y_real)
cross_score = real_clf.score(X_synthetic_flat, y_synthetic.numpy())
print(f"Train on real, test on synthetic score: {cross_score:.4f}")

print("\nSynthetic dataset generation with classifier guidance complete!")