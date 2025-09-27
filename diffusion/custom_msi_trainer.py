from denoising_diffusion_pytorch import Trainer
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import sqrtm
from tqdm import tqdm
from pathlib import Path
import math

class MSITrainer(Trainer):
    def __init__(
        self,
        diffusion_model,
        *,
        dataloader=None,
        autoencoder_encoder=None, 
        lr_scheduler_type=None,   
        lr_warmup_steps=0,        
        lr_min=0.0,               
        calculate_msi_fid=False,  
        msi_fid_frequency=2000,   
        msi_fid_samples=64,       
        save_best_and_latest_only=False, 
        class_conditioned=True, # new
        **kwargs
    ):
        super().__init__(
            diffusion_model,
            dataloader=dataloader,
            **kwargs
        )

        
        self.class_conditioned = class_conditioned
        
        self.save_best_and_latest_only = save_best_and_latest_only
        
        # msi specific fid
        self.calculate_msi_fid = calculate_msi_fid
        self.msi_fid_frequency = msi_fid_frequency
        self.msi_fid_samples = msi_fid_samples
        self.encoder = autoencoder_encoder
        
        if self.encoder is not None:
            self.encoder.eval()
            
        # lr scheduler
        self.lr_scheduler_type = lr_scheduler_type
        self.lr_warmup_steps = lr_warmup_steps
        self.lr_min = lr_min
        self.initial_lr = self.accelerator.unwrap_model(self.opt).param_groups[0]['lr']
        
        # tracking metrics
        self.loss_history = []
        self.lr_history = []
        self.msi_fid_history = []
        self.msi_fid_step_history = []
        
        # reference fid
        if self.calculate_msi_fid and self.encoder is not None:
            self.reference_fid = self.calculate_reference_fid(self.ds)
            print(f"Reference FID between two halves of the dataset: {self.reference_fid}")
            
        self.plots_folder = Path(self.results_folder) / 'plots'
        self.plots_folder.mkdir(exist_ok=True)
      
        self.best_msi_fid = float('inf')
    
    def calculate_reference_fid(self, full_dataset, seed=42):
        
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        dataset_size = len(full_dataset)
        indices = np.random.permutation(dataset_size)
        
        # split data in two halves
        split = dataset_size // 2
        indices_1 = indices[:split]
        indices_2 = indices[split:2*split]
        
        # convert
        real_samples_1 = torch.stack([full_dataset[i][0] for i in indices_1])
        real_samples_2 = torch.stack([full_dataset[i][0] for i in indices_2])
        
        # compute fid
        self.encoder.eval()
        with torch.no_grad():
            real_features_1 = self.encoder(real_samples_1.to(self.device)).cpu().numpy()
            real_features_2 = self.encoder(real_samples_2.to(self.device)).cpu().numpy()
        
        # mean en covariance
        mu_1 = np.mean(real_features_1, axis=0)
        sigma_1 = np.cov(real_features_1, rowvar=False)
        
        mu_2 = np.mean(real_features_2, axis=0)
        sigma_2 = np.cov(real_features_2, rowvar=False)
        
        # fid score
        diff = mu_1 - mu_2
        covmean = sqrtm(sigma_1 @ sigma_2)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        
        fid = np.sum(diff**2) + np.trace(sigma_1 + sigma_2 - 2*covmean)
        return fid
    
    def calculate_msi_fid_score(self):
        # # Check if this is a class-conditioned model
        # if not self.class_conditioned:
        #     return super().calculate_msi_fid_score()
        
        samples = []
        
        # generate samples with class conditioning by sampling from both classes equally
        self.ema.ema_model.eval()
        with torch.no_grad():
            batch_size = min(self.batch_size, self.msi_fid_samples // 2)
            
            # samples for class 0
            class_0_labels = torch.zeros(batch_size, dtype=torch.long, device=self.device)
            for _ in range(max(1, (self.msi_fid_samples // 2) // batch_size)):
                sample = self.ema.ema_model.sample(class_0_labels, batch_size)
                samples.append(sample)
            
            # samples for class 1
            class_1_labels = torch.ones(batch_size, dtype=torch.long, device=self.device)
            for _ in range(max(1, (self.msi_fid_samples // 2) // batch_size)):
                sample = self.ema.ema_model.sample(class_1_labels, batch_size)
                samples.append(sample)
        
        samples = torch.cat(samples, dim=0)[:self.msi_fid_samples]
        
        # calculate fid
        real_indices = np.random.choice(len(self.ds), size=self.msi_fid_samples, replace=False)
        real_samples = torch.stack([self.ds[i][0] for i in real_indices])  # assuming ds returns (image, label)
        
        self.encoder.eval()
        with torch.no_grad():
            real_features = self.encoder(real_samples.to(self.device)).cpu().numpy()
            gen_features = self.encoder(samples.to(self.device)).cpu().numpy()
        
        # mean and covariance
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
    
    def update_learning_rate(self):
        
        if self.lr_scheduler_type is None:
            return self.initial_lr
            
        # different scheduler types
        if self.step < self.lr_warmup_steps:
            # linear warmup
            lr = self.initial_lr * (self.step / self.lr_warmup_steps)
        else:
            progress = (self.step - self.lr_warmup_steps) / (self.train_num_steps - self.lr_warmup_steps)
            progress = min(1.0, progress)
            
            if self.lr_scheduler_type == 'linear':
                # linear decay
                lr = self.initial_lr - (self.initial_lr - self.lr_min) * progress
            elif self.lr_scheduler_type == 'cosine':
                # cosine decay
                lr = self.lr_min + 0.5 * (self.initial_lr - self.lr_min) * (1 + np.cos(np.pi * progress))
            else:
                # default
                return self.initial_lr
        
        # update lr
        for param_group in self.accelerator.unwrap_model(self.opt).param_groups:
            param_group['lr'] = lr
            
        return lr
    
    def plot_metrics(self):
        """plot loss history, FID history, learning rate"""
        num_plots = 2 + (1 if len(self.msi_fid_history) > 0 else 0)  # Loss + LR + optioneel FID
        
        plt.figure(figsize=(15, 5))
        
        # loss history
        plt.subplot(1, num_plots, 1)
        plt.plot(self.loss_history)
        plt.title('Training Loss')
        plt.xlabel('Step')
        plt.ylabel('Loss')
        
        if len(self.loss_history) > 100:
            # smoothed loss
            window_size = min(100, len(self.loss_history) // 10)
            smoothed_loss = np.convolve(self.loss_history, np.ones(window_size)/window_size, mode='valid')
            plt.plot(range(window_size-1, len(self.loss_history)), smoothed_loss, 'r-', linewidth=2)
            plt.legend(['Raw Loss', f'Smoothed (window={window_size})'])
            
        # learning rate history
        plt.subplot(1, num_plots, 2)
        plt.plot(self.lr_history)
        plt.title('Learning Rate')
        plt.xlabel('Step')
        plt.ylabel('Learning Rate')
        plt.yscale('log')  # log scale
        
        # msi fid
        if len(self.msi_fid_history) > 0:
            plt.subplot(1, num_plots, 3)
            plt.plot(self.msi_fid_step_history, self.msi_fid_history, 'o-')
            plt.axhline(y=self.reference_fid, color='r', linestyle='--', label=f'Reference: {self.reference_fid:.2f}')
            plt.title('MSI FID Score')
            plt.xlabel('Step')
            plt.ylabel('FID Score')
            plt.legend()
        
        plt.tight_layout()
        plt.savefig(str(self.plots_folder / f'metrics_step_{self.step}.png'))
        
        # raw data
        np.save(str(self.plots_folder / 'loss_history.npy'), np.array(self.loss_history))
        np.save(str(self.plots_folder / 'lr_history.npy'), np.array(self.lr_history))
        
        if len(self.msi_fid_history) > 0:
            fid_data = np.column_stack((self.msi_fid_step_history, self.msi_fid_history))
            np.save(str(self.plots_folder / 'msi_fid_history.npy'), fid_data)
        
        plt.close()
    
    def train(self):
        accelerator = self.accelerator
        device = accelerator.device

        with tqdm(initial=self.step, total=self.train_num_steps, disable=not accelerator.is_main_process) as pbar:
            while self.step < self.train_num_steps:
                self.model.train()

                total_loss = 0.

                for _ in range(self.gradient_accumulate_every):
                    batch = next(self.dl)
                    
                    # split into data and labels for class conditioning
                    if self.class_conditioned and isinstance(batch, (tuple, list)) and len(batch) == 2:
                        data, labels = batch
                        data = data.to(device)
                        labels = labels.to(device)
                    else:
                        data = batch.to(device)
                        labels = None  

                    with self.accelerator.autocast():
                        # include labels
                        loss = self.model(data, labels) if self.class_conditioned and labels is not None else self.model(data)
                        loss = loss / self.gradient_accumulate_every
                        total_loss += loss.item()

                    self.accelerator.backward(loss)

                # track loss
                self.loss_history.append(total_loss)
                
                # update lr
                lr = self.update_learning_rate()
                self.lr_history.append(lr)
                
                pbar.set_description(f'loss: {total_loss:.4f} lr: {lr:.2e}')

                accelerator.wait_for_everyone()
                accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                self.opt.step()
                self.opt.zero_grad()

                accelerator.wait_for_everyone()

                self.step += 1
                if accelerator.is_main_process:
                    self.ema.update()

                    # msi fid
                    if self.calculate_msi_fid and self.step % self.msi_fid_frequency == 0:
                        msi_fid = self.calculate_msi_fid_score()
                        self.msi_fid_history.append(msi_fid)
                        self.msi_fid_step_history.append(self.step)
                        print(f'Step {self.step}: MSI FID score = {msi_fid:.4f} (reference: {self.reference_fid:.4f})')
                        
                        # plot metrics
                        self.plot_metrics()
                        
                        # save best model if fid is better
                        if msi_fid < self.best_msi_fid:
                            self.best_msi_fid = msi_fid
                            torch.save(self.ema.ema_model.state_dict(), str(self.results_folder / 'best_model.pt'))
                            print(f"New best MSI FID: {msi_fid:.4f}, model saved")

                    if self.step != 0 and self.step % self.save_and_sample_every == 0:
                        self.ema.ema_model.eval()

                        with torch.inference_mode():
                            milestone = self.step // self.save_and_sample_every
                            batches = self.num_to_groups(self.num_samples, self.batch_size)
                            
                            # class conditioning during sampling
                            if self.class_conditioned:
                                # generate samples (balanced)
                                all_images_list = []
                                for n in batches:
                                    n_half = n // 2
                                    remainder = n % 2
                                    
                                    # class 0 
                                    class_0_labels = torch.zeros(n_half, dtype=torch.long, device=device)
                                    samples_0 = self.ema.ema_model.sample(class_0_labels, batch_size=n_half)
                                    all_images_list.append(samples_0)
                                    
                                    # class 1
                                    class_1_labels = torch.ones(n_half + remainder, dtype=torch.long, device=device)
                                    samples_1 = self.ema.ema_model.sample(class_1_labels, batch_size=n_half + remainder)
                                    all_images_list.append(samples_1)
                            else:
                                # non-conditional sampling
                                all_images_list = list(map(lambda n: self.ema.ema_model.sample(batch_size=n), batches))

                        all_images = torch.cat(all_images_list, dim=0)
                        
                        # save npy format 
                        all_images_np = all_images.cpu().numpy()
                        np.save(str(self.results_folder / f'sample-{milestone}.npy'), all_images_np)

                        # library fid, not used
                        fid_score = None
                        if self.calculate_fid:
                            fid_score = self.fid_scorer.fid_score()
                            accelerator.print(f'Library FID score: {fid_score}')

                        if self.save_best_and_latest_only:
                            # library fid, not used
                            if self.calculate_fid and not self.use_msi_fid_for_best:
                                if self.best_fid > fid_score:
                                    self.best_fid = fid_score
                                    self.save("best")
                            self.save("latest")
                        else:
                            self.save(milestone)
                            
                        # plot metrics
                        self.plot_metrics()

                pbar.update(1)

        accelerator.print('training complete')
        
        # final plot
        if accelerator.is_main_process:
            self.plot_metrics()
            
    def num_to_groups(self, num, divisor):
        groups = num // divisor
        remainder = num % divisor
        arr = [divisor] * groups
        if remainder > 0:
            arr.append(remainder)
        return arr