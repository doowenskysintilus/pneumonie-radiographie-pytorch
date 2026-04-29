# Pipeline d'entraînement

from models.train import train_autoencoder
from models.gan import train_gan


import torch
import os
from src.config.config import PROCESSED_DATA_DIR

def run_training():
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    # Entraînement et sauvegarde de l'autoencoder
    auto_path = os.path.join(PROCESSED_DATA_DIR, "autoencoder.pth")
    model = train_autoencoder(save_path=auto_path)
    # Entraînement et sauvegarde du GAN
    gan_path = os.path.join(PROCESSED_DATA_DIR, "gan.pth")
    train_gan(save_path=gan_path)

if __name__ == "__main__":
    run_training()
# Pipeline d'entraînement

from models.train import train_autoencoder
from models.gan import train_gan


import torch
import os
from src.config.config import PROCESSED_DATA_DIR

def run_training():
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    # Entraînement et sauvegarde de l'autoencoder
    auto_path = os.path.join(PROCESSED_DATA_DIR, "autoencoder.pth")
    model = train_autoencoder(save_path=auto_path)
    # Entraînement et sauvegarde du GAN
    gan_path = os.path.join(PROCESSED_DATA_DIR, "gan.pth")
    train_gan(save_path=gan_path)

if __name__ == "__main__":
    run_training()
