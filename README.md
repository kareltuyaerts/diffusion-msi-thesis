# Denoising Diffusion Probabilistic Models for Mass Spectrometry Imaging

This repository contains the implementation of a **Denoising Diffusion Probabilistic Model (DDPM)** for generating synthetic **Mass Spectrometry Imaging (MSI)** data. The goal is to explore diffusion models for data augmentation in MSI-based classification tasks.

## Project Summary

This project investigates whether DDPM-generated MSI data can enhance classification performance in a visceral pain model. The pipeline includes preprocessing raw MSI data, training a DDPM on spatial patches in a reduced spectral space, generating synthetic data, and evaluating its impact via downstream classification.

## Directory Structure

- `diffusion/` – DDPM training and sampling code (U-Net architecture, noise schedule, etc.)
- `classification/` – SVM classifier for patch-level CPH vs. naive classification
- `preprocessing/` – Data loading, binning, normalization, NMF decomposition, patch extraction
- `slurm/` – SLURM scripts for running experiments on HPC clusters
- Jupyter notebooks in all folders visualizations and debugging

## Workflow

1. **Preprocessing**
   - Binning of m/z values
   - Truncation and TIC normalization
   - NMF to 20 components
   - Extraction of non-overlapping 16×16 spatial patches

2. **Diffusion Modeling**
   - DDPM trained on NMF-encoded MSI patches
   - Sampling produces synthetic MSI patches in latent space

3. **Classification**
   - SVM trained on real and/or synthetic data (three different experiments)
   - Evaluation of performance impact from synthetic augmentation

## Dataset

- 8 colon MSI samples (4 CPH, 4 naive)
- Total of 2520 16×16 patches after preprocessing

## Reference

Based on the dataset from:  
**Interpretable dimensionality reduction and classification of mass spectrometry imaging data in a visceral pain model via non-negative matrix factorization**  
[Link to paper](https://pubmed.ncbi.nlm.nih.gov/39388402/)
