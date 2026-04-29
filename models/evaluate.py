# Évaluation du modèle (exemple)
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

def evaluate_autoencoder(model, loader):
    device = next(model.parameters()).device
    model.eval()
    criterion = nn.MSELoss()
    total_loss = 0
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, imgs)
            total_loss += loss.item() * imgs.size(0)
    avg_loss = total_loss / len(loader.dataset)
    print(f"Autoencoder Loss: {avg_loss:.4f}")
    return avg_loss

def evaluate_classifier(model, loader):
    device = next(model.parameters()).device
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    print(f"Accuracy: {acc:.4f}")
    print("Confusion matrix:\n", cm)
    return acc, cm
# Évaluation du modèle (exemple)
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

def evaluate_autoencoder(model, loader):
    device = next(model.parameters()).device
    model.eval()
    criterion = nn.MSELoss()
    total_loss = 0
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, imgs)
            total_loss += loss.item() * imgs.size(0)
    avg_loss = total_loss / len(loader.dataset)
    print(f"Autoencoder Loss: {avg_loss:.4f}")
    return avg_loss

def evaluate_classifier(model, loader):
    device = next(model.parameters()).device
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)
    print(f"Accuracy: {acc:.4f}")
    print("Confusion matrix:\n", cm)
    return acc, cm
