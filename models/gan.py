import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import os
from src.data.ingestion import get_dataloaders
from src.config.config import IMG_SIZE, BATCH_SIZE

class Generator(nn.Module):
    def __init__(self, noise_dim=100):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(noise_dim, 256*19*19),
            nn.BatchNorm1d(256*19*19),
            nn.LeakyReLU(0.2),
            nn.Unflatten(1, (256, 19, 19)),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),
            nn.Tanh()
        )
    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Flatten(),
            nn.Linear(128*19*19, 1)
        )
    def forward(self, x):
        return self.model(x)

def train_gan(epochs=10, noise_dim=100, lr=1e-4, save_path=None):
    train_loader, _, _ = get_dataloaders()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generator = Generator(noise_dim).to(device)
    discriminator = Discriminator().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer_g = optim.Adam(generator.parameters(), lr=lr)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr)
    for epoch in range(epochs):
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
            batch_size = imgs.size(0)
            # Train Discriminator
            noise = torch.randn(batch_size, noise_dim, device=device)
            fake_imgs = generator(noise)
            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)
            optimizer_d.zero_grad()
            real_out = discriminator(imgs)
            fake_out = discriminator(fake_imgs.detach())
            d_loss = criterion(real_out, real_labels) + criterion(fake_out, fake_labels)
            d_loss.backward()
            optimizer_d.step()
            # Train Generator
            optimizer_g.zero_grad()
            fake_out = discriminator(fake_imgs)
            g_loss = criterion(fake_out, real_labels)
            g_loss.backward()
            optimizer_g.step()
        print(f"Epoch {epoch+1}/{epochs} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
    if save_path:
        torch.save({
            'generator': generator.state_dict(),
            'discriminator': discriminator.state_dict()
        }, save_path)
        print(f"GAN sauvegardé dans {save_path}")
    return generator, discriminator

def load_gan(generator, discriminator, path):
    checkpoint = torch.load(path, map_location='cpu')
    generator.load_state_dict(checkpoint['generator'])
    discriminator.load_state_dict(checkpoint['discriminator'])
    print(f"GAN chargé depuis {path}")
    return generator, discriminator
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import os
from src.data.ingestion import get_dataloaders
from src.config.config import IMG_SIZE, BATCH_SIZE

class Generator(nn.Module):
    def __init__(self, noise_dim=100):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(noise_dim, 256*19*19),
            nn.BatchNorm1d(256*19*19),
            nn.LeakyReLU(0.2),
            nn.Unflatten(1, (256, 19, 19)),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),
            nn.Tanh()
        )
    def forward(self, z):
        return self.model(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Flatten(),
            nn.Linear(128*19*19, 1)
        )
    def forward(self, x):
        return self.model(x)

def train_gan(epochs=10, noise_dim=100, lr=1e-4, save_path=None):
    train_loader, _, _ = get_dataloaders()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generator = Generator(noise_dim).to(device)
    discriminator = Discriminator().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer_g = optim.Adam(generator.parameters(), lr=lr)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr)
    for epoch in range(epochs):
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
            batch_size = imgs.size(0)
            # Train Discriminator
            noise = torch.randn(batch_size, noise_dim, device=device)
            fake_imgs = generator(noise)
            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)
            optimizer_d.zero_grad()
            real_out = discriminator(imgs)
            fake_out = discriminator(fake_imgs.detach())
            d_loss = criterion(real_out, real_labels) + criterion(fake_out, fake_labels)
            d_loss.backward()
            optimizer_d.step()
            # Train Generator
            optimizer_g.zero_grad()
            fake_out = discriminator(fake_imgs)
            g_loss = criterion(fake_out, real_labels)
            g_loss.backward()
            optimizer_g.step()
        print(f"Epoch {epoch+1}/{epochs} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
    if save_path:
        torch.save({
            'generator': generator.state_dict(),
            'discriminator': discriminator.state_dict()
        }, save_path)
        print(f"GAN sauvegardé dans {save_path}")
    return generator, discriminator

def load_gan(generator, discriminator, path):
    checkpoint = torch.load(path, map_location='cpu')
    generator.load_state_dict(checkpoint['generator'])
    discriminator.load_state_dict(checkpoint['discriminator'])
    print(f"GAN chargé depuis {path}")
    return generator, discriminator
