import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out

class MSI_Autoencoder(nn.Module):
    def __init__(self, input_channels=20, latent_dim=256):
        super().__init__()
        
        # encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            ResidualBlock(64, 64),
            nn.MaxPool2d(2),  # (64, 8, 8)
            
            nn.Conv2d(64, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            ResidualBlock(128, 128),
            nn.MaxPool2d(2),  # (128, 4, 4)
            
            nn.Conv2d(128, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256 * 4 * 4, latent_dim),
            nn.BatchNorm1d(latent_dim)
        )
        
        # decoder
        self.decoder_linear = nn.Sequential(
            nn.Linear(latent_dim, 256 * 4 * 4),
            nn.BatchNorm1d(256 * 4 * 4),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        self.decoder_conv = nn.Sequential(
            nn.Unflatten(1, (256, 4, 4)),
            
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # (128, 8, 8)
            nn.BatchNorm2d(128),
            nn.ReLU(),
            ResidualBlock(128, 128),
            
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # (64, 16, 16)
            nn.BatchNorm2d(64),
            nn.ReLU(),
            ResidualBlock(64, 64),
            
            nn.Conv2d(64, input_channels, 3, padding=1),
            nn.Sigmoid()  # sigmoid for output normalization
        )
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z):
        z = self.decoder_linear(z)
        return self.decoder_conv(z)
    
    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)


