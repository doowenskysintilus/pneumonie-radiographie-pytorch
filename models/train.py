# Entraînement du modèle (autoencoder ou GAN)
import torch
from torch import nn, optim
from src.data.ingestion import get_dataloaders
from src.config.config import IMG_SIZE

class Autoencoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(IMG_SIZE*IMG_SIZE*3, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, IMG_SIZE*IMG_SIZE*3),
            nn.Sigmoid(),
            nn.Unflatten(1, (3, IMG_SIZE, IMG_SIZE))
        )
    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


import os
def train_autoencoder(epochs=10, lr=1e-3, save_path=None):
    train_loader, _, _ = get_dataloaders()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Autoencoder().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, imgs)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_loader.dataset)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {train_loss:.4f}")
    if save_path:
        torch.save(model.state_dict(), save_path)
        print(f"Autoencoder sauvegardé dans {save_path}")
    return model

def load_autoencoder(model, path):
    model.load_state_dict(torch.load(path, map_location='cpu'))
    print(f"Autoencoder chargé depuis {path}")
    return model
# Entraînement du modèle (autoencoder ou GAN)
import torch
from torch import nn, optim
from src.data.ingestion import get_dataloaders
from src.config.config import IMG_SIZE

class Autoencoder(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(IMG_SIZE*IMG_SIZE*3, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, IMG_SIZE*IMG_SIZE*3),
            nn.Sigmoid(),
            nn.Unflatten(1, (3, IMG_SIZE, IMG_SIZE))
        )
    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out


import os
def train_autoencoder(epochs=10, lr=1e-3, save_path=None):
    train_loader, _, _ = get_dataloaders()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Autoencoder().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, imgs)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_loader.dataset)
        print(f"Epoch {epoch+1}/{epochs}, Loss: {train_loss:.4f}")
    if save_path:
        torch.save(model.state_dict(), save_path)
        print(f"Autoencoder sauvegardé dans {save_path}")
    return model

def load_autoencoder(model, path):
    model.load_state_dict(torch.load(path, map_location='cpu'))
    print(f"Autoencoder chargé depuis {path}")
    return model
