import sys
import os
# Ajout automatique de la racine du projet au PYTHONPATH si besoin
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
# Script d'entraînement et d'évaluation multi-modèles
from src.config.arguments import get_args
import torch
import os
from src.data.ingestion import get_dataloaders
from src.features.feature_engineering import extract_features
from src.data.transformation import transform_data
from src.data.validation import validate_data
from models.cnn_classifier import CNNClassifier
from models.vae import VAE
from models.gan import Generator, Discriminator, train_gan
from models.denoise_autoencoder import DenoiseAutoencoder
from models.train import train_autoencoder
from models.evaluate import evaluate_autoencoder, evaluate_classifier
from src.config.config import PROCESSED_DATA_DIR, IMG_SIZE


def train_and_evaluate(model_name, epochs=10, lr=1e-3, save_path=None):
    train_loader, test_loader, val_loader = get_dataloaders()
    # Validation des données
    validate_data(train_loader)
    validate_data(test_loader)
    validate_data(val_loader)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if model_name == 'cnn':
        model = CNNClassifier().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.CrossEntropyLoss()
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                # Exemple d'utilisation de transform_data (pas de bruit pour CNN)
                imgs = transform_data(imgs, noise=False)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * imgs.size(0)
            avg_loss = total_loss / len(train_loader.dataset)
            print(f"[CNN] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        if save_path:
            torch.save(model.state_dict(), save_path)
        acc, cm = evaluate_classifier(model, val_loader)
        print(f"[CNN] Accuracy: {acc:.4f}\nConfusion matrix:\n{cm}")
    elif model_name == 'vae':
        model = VAE().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.MSELoss()
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for imgs, _ in train_loader:
                imgs = imgs.to(device)
                # Ajout de bruit si souhaité (exemple)
                imgs = transform_data(imgs, noise=True)
                # Extraction de features (flatten)
                imgs_flat = extract_features(imgs)
                optimizer.zero_grad()
                recon, mu, logvar = model(imgs_flat)
                loss = criterion(recon.view(imgs.size(0), -1), imgs_flat)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * imgs.size(0)
            avg_loss = total_loss / len(train_loader.dataset)
            print(f"[VAE] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        if save_path:
            torch.save(model.state_dict(), save_path)
        def vae_eval_wrapper(model, loader):
            device = next(model.parameters()).device
            model.eval()
            criterion = torch.nn.MSELoss()
            total_loss = 0
            with torch.no_grad():
                for imgs, _ in loader:
                    imgs = imgs.to(device)
                    imgs_flat = imgs.view(imgs.size(0), -1)
                    recon, mu, logvar = model(imgs_flat)
                    loss = criterion(recon.view(imgs.size(0), -1), imgs_flat)
                    total_loss += loss.item() * imgs.size(0)
            avg_loss = total_loss / len(loader.dataset)
            print(f"[VAE] Validation Loss: {avg_loss:.4f}")
            return avg_loss
        vae_eval_wrapper(model, val_loader)
    elif model_name == 'gan':
        train_gan(epochs=epochs, save_path=save_path)
    elif model_name == 'denoise_autoencoder':
        model = DenoiseAutoencoder().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.MSELoss()
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for imgs, _ in train_loader:
                imgs = imgs.to(device)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, imgs)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * imgs.size(0)
            avg_loss = total_loss / len(train_loader.dataset)
            print(f"[DenoiseAutoencoder] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        if save_path:
            torch.save(model.state_dict(), save_path)
        evaluate_autoencoder(model, val_loader)
    elif model_name == 'autoencoder':
        train_autoencoder(epochs=epochs, lr=lr, save_path=save_path)
    else:
        print(f"Modèle non reconnu: {model_name}")


def main():
    args = get_args()
    # On utilise les arguments du parser centralisé
    if not hasattr(args, 'save_path') or args.save_path is None:
        os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
        args.save_path = os.path.join(PROCESSED_DATA_DIR, f"{args.model}.pth")
    train_and_evaluate(args.model, args.epochs, args.learning_rate, args.save_path)

if __name__ == "__main__":
    main()
import sys
import os
# Ajout automatique de la racine du projet au PYTHONPATH si besoin
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
# Script d'entraînement et d'évaluation multi-modèles
from src.config.arguments import get_args
import torch
import os
from src.data.ingestion import get_dataloaders
from src.features.feature_engineering import extract_features
from src.data.transformation import transform_data
from src.data.validation import validate_data
from models.cnn_classifier import CNNClassifier
from models.vae import VAE
from models.gan import Generator, Discriminator, train_gan
from models.denoise_autoencoder import DenoiseAutoencoder
from models.train import train_autoencoder
from models.evaluate import evaluate_autoencoder, evaluate_classifier
from src.config.config import PROCESSED_DATA_DIR, IMG_SIZE


def train_and_evaluate(model_name, epochs=10, lr=1e-3, save_path=None):
    train_loader, test_loader, val_loader = get_dataloaders()
    # Validation des données
    validate_data(train_loader)
    validate_data(test_loader)
    validate_data(val_loader)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if model_name == 'cnn':
        model = CNNClassifier().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.CrossEntropyLoss()
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                # Exemple d'utilisation de transform_data (pas de bruit pour CNN)
                imgs = transform_data(imgs, noise=False)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * imgs.size(0)
            avg_loss = total_loss / len(train_loader.dataset)
            print(f"[CNN] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        if save_path:
            torch.save(model.state_dict(), save_path)
        acc, cm = evaluate_classifier(model, val_loader)
        print(f"[CNN] Accuracy: {acc:.4f}\nConfusion matrix:\n{cm}")
    elif model_name == 'vae':
        model = VAE().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.MSELoss()
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for imgs, _ in train_loader:
                imgs = imgs.to(device)
                # Ajout de bruit si souhaité (exemple)
                imgs = transform_data(imgs, noise=True)
                # Extraction de features (flatten)
                imgs_flat = extract_features(imgs)
                optimizer.zero_grad()
                recon, mu, logvar = model(imgs_flat)
                loss = criterion(recon.view(imgs.size(0), -1), imgs_flat)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * imgs.size(0)
            avg_loss = total_loss / len(train_loader.dataset)
            print(f"[VAE] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        if save_path:
            torch.save(model.state_dict(), save_path)
        def vae_eval_wrapper(model, loader):
            device = next(model.parameters()).device
            model.eval()
            criterion = torch.nn.MSELoss()
            total_loss = 0
            with torch.no_grad():
                for imgs, _ in loader:
                    imgs = imgs.to(device)
                    imgs_flat = imgs.view(imgs.size(0), -1)
                    recon, mu, logvar = model(imgs_flat)
                    loss = criterion(recon.view(imgs.size(0), -1), imgs_flat)
                    total_loss += loss.item() * imgs.size(0)
            avg_loss = total_loss / len(loader.dataset)
            print(f"[VAE] Validation Loss: {avg_loss:.4f}")
            return avg_loss
        vae_eval_wrapper(model, val_loader)
    elif model_name == 'gan':
        train_gan(epochs=epochs, save_path=save_path)
    elif model_name == 'denoise_autoencoder':
        model = DenoiseAutoencoder().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = torch.nn.MSELoss()
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for imgs, _ in train_loader:
                imgs = imgs.to(device)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, imgs)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * imgs.size(0)
            avg_loss = total_loss / len(train_loader.dataset)
            print(f"[DenoiseAutoencoder] Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
        if save_path:
            torch.save(model.state_dict(), save_path)
        evaluate_autoencoder(model, val_loader)
    elif model_name == 'autoencoder':
        train_autoencoder(epochs=epochs, lr=lr, save_path=save_path)
    else:
        print(f"Modèle non reconnu: {model_name}")


def main():
    args = get_args()
    # On utilise les arguments du parser centralisé
    if not hasattr(args, 'save_path') or args.save_path is None:
        os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
        args.save_path = os.path.join(PROCESSED_DATA_DIR, f"{args.model}.pth")
    train_and_evaluate(args.model, args.epochs, args.learning_rate, args.save_path)

if __name__ == "__main__":
    main()
