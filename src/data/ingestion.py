# Ingestion des données

import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from src.config.config import RAW_DATA_DIR, IMG_SIZE, BATCH_SIZE
from api.utils.logger import logger

def get_dataloaders():
    logger.info("Initialisation des transformations d'images pour les DataLoaders.")
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    logger.info("Chargement du dataset d'entraînement depuis %s", os.path.join(RAW_DATA_DIR, 'train'))
    train_dataset = datasets.ImageFolder(os.path.join(RAW_DATA_DIR, 'train'), transform=transform)
    logger.info("Chargement du dataset de test depuis %s", os.path.join(RAW_DATA_DIR, 'test'))
    test_dataset = datasets.ImageFolder(os.path.join(RAW_DATA_DIR, 'test'), transform=transform)
    logger.info("Chargement du dataset de validation depuis %s", os.path.join(RAW_DATA_DIR, 'val'))
    val_dataset = datasets.ImageFolder(os.path.join(RAW_DATA_DIR, 'val'), transform=transform)
    logger.info("Création des DataLoaders avec batch_size=%d", BATCH_SIZE)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    logger.info("DataLoaders prêts à l'emploi.")
    return train_loader, test_loader, val_loader
# Ingestion des données

import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from src.config.config import RAW_DATA_DIR, IMG_SIZE, BATCH_SIZE
from api.utils.logger import logger

def get_dataloaders():
    logger.info("Initialisation des transformations d'images pour les DataLoaders.")
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    logger.info("Chargement du dataset d'entraînement depuis %s", os.path.join(RAW_DATA_DIR, 'train'))
    train_dataset = datasets.ImageFolder(os.path.join(RAW_DATA_DIR, 'train'), transform=transform)
    logger.info("Chargement du dataset de test depuis %s", os.path.join(RAW_DATA_DIR, 'test'))
    test_dataset = datasets.ImageFolder(os.path.join(RAW_DATA_DIR, 'test'), transform=transform)
    logger.info("Chargement du dataset de validation depuis %s", os.path.join(RAW_DATA_DIR, 'val'))
    val_dataset = datasets.ImageFolder(os.path.join(RAW_DATA_DIR, 'val'), transform=transform)
    logger.info("Création des DataLoaders avec batch_size=%d", BATCH_SIZE)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    logger.info("DataLoaders prêts à l'emploi.")
    return train_loader, test_loader, val_loader
