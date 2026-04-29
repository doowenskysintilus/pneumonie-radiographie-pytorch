
from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import JSONResponse, HTMLResponse
import torch
from torchvision import transforms
from PIL import Image
import io
import os
import sys

# Ajout du chemin racine pour les imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.cnn_classifier import CNNClassifier
from models.vae import VAE
from models.denoise_autoencoder import DenoiseAutoencoder
from models.train import Autoencoder
from models.gan import Discriminator
from src.config.config import IMG_SIZE

MODEL_PATHS = {
    "cnn": os.path.join(project_root, "data/processed", "cnn.pth"),
    "vae": os.path.join(project_root, "data/processed", "vae.pth"),
    "autoencoder": os.path.join(project_root, "data/processed", "autoencoder.pth"),
    "denoise_autoencoder": os.path.join(project_root, "data/processed", "denoise_autoencoder.pth"),
    "gan": os.path.join(project_root, "data/processed", "gan.pth"),
}

def load_model(model_name):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if model_name == "cnn":
        model = CNNClassifier()
        path = MODEL_PATHS["cnn"]
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        return model
    elif model_name == "vae":
        model = VAE()
        path = MODEL_PATHS["vae"]
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        return model
    elif model_name == "autoencoder":
        model = Autoencoder()
        path = MODEL_PATHS["autoencoder"]
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        return model
    elif model_name == "denoise_autoencoder":
        model = DenoiseAutoencoder()
        path = MODEL_PATHS["denoise_autoencoder"]
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        return model
    elif model_name == "gan":
        model = Discriminator()
        path = MODEL_PATHS["gan"]
        checkpoint = torch.load(path, map_location=device)
        model.load_state_dict(checkpoint['discriminator'])
        model.eval()
        return model
    else:
        raise ValueError(f"Modèle non supporté: {model_name}")

def preprocess_image(image_bytes):
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return transform(image).unsqueeze(0)

app = FastAPI()

@app.get("/")
def root():
    return {"message": "API opérationnelle"}

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model: str = Query("cnn", enum=["cnn", "vae", "autoencoder", "denoise_autoencoder", "gan"])
):
    image_bytes = await file.read()
    input_tensor = preprocess_image(image_bytes)
    model_instance = load_model(model)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_tensor = input_tensor.to(device)
    model_instance = model_instance.to(device)
    with torch.no_grad():
        if model == "cnn":
            outputs = model_instance(input_tensor)
            pred = torch.argmax(outputs, dim=1).item()
            label = "PNEUMONIA" if pred == 1 else "NORMAL"
            return {"prediction": int(pred), "label": label}
        elif model == "vae":
            recon, mu, logvar = model_instance(input_tensor.view(1, -1))
            # Pour VAE, on retourne la reconstruction sous forme d'image base64 ou un score de reconstruction
            return {"message": "VAE utilisé, reconstruction calculée."}
        elif model == "autoencoder":
            recon = model_instance(input_tensor.view(1, -1))
            return {"message": "Autoencoder utilisé, reconstruction calculée."}
        elif model == "denoise_autoencoder":
            recon = model_instance(input_tensor)
            return {"message": "Denoise autoencoder utilisé, reconstruction calculée."}
        elif model == "gan":
            score = model_instance(input_tensor)
            return {"gan_score": score.cpu().numpy().tolist()}
    return {"error": "Modèle non supporté ou erreur de prédiction."}

@app.get("/ui", response_class=HTMLResponse)
def upload_ui():
    return """
    <!DOCTYPE html>
    <html lang='fr'>
    <head>
        <meta charset='UTF-8'>
        <meta name='viewport' content='width=device-width, initial-scale=1.0'>
        <title>Prédiction Pneumonie - Demo UI</title>
        <style>
            body { font-family: Arial, sans-serif; background: #f7f7f7; margin: 0; padding: 0; }
            .container { max-width: 420px; margin: 40px auto; background: #fff; border-radius: 10px; box-shadow: 0 2px 8px #0001; padding: 2em; }
            h2 { text-align: center; color: #2c3e50; }
            label { display: block; margin-top: 1em; color: #34495e; }
            input[type=file], select { width: 100%; margin-top: 0.5em; }
            button { margin-top: 1.5em; width: 100%; padding: 0.7em; background: #3498db; color: #fff; border: none; border-radius: 5px; font-size: 1em; cursor: pointer; }
            button:hover { background: #217dbb; }
            .preview { margin: 1em 0; text-align: center; }
            .preview img { max-width: 200px; max-height: 200px; border-radius: 8px; border: 1px solid #ddd; }
            .result { background: #f0f8ff; border-radius: 6px; padding: 1em; margin-top: 1em; font-family: monospace; color: #222; }
        </style>
    </head>
    <body>
        <div class='container'>
            <h2>Prédiction Pneumonie</h2>
            <form id='predictForm'>
                <label for='file'>Image à analyser :</label>
                <input name='file' id='file' type='file' accept='image/*' required>
                <div class='preview' id='preview'></div>
                <label for='model'>Modèle :</label>
                <select name='model' id='model'>
                    <option value='cnn'>CNN</option>
                    <option value='vae'>VAE</option>
                    <option value='autoencoder'>Autoencoder</option>
                    <option value='denoise_autoencoder'>Denoise Autoencoder</option>
                    <option value='gan'>GAN (Discriminateur)</option>
                </select>
                <button type='submit'>Prédire</button>
            </form>
            <div id='result-text' style='display:none; font-size:1.1em; font-weight:bold; color:#2c3e50; margin-top:1em;'></div>
            <div class='result' id='result' style='display:none;'></div>
        </div>
        <script>
        const form = document.getElementById('predictForm');
        const fileInput = document.getElementById('file');
        const preview = document.getElementById('preview');
        const resultDiv = document.getElementById('result');
        fileInput.addEventListener('change', () => {
            preview.innerHTML = '';
            const file = fileInput.files[0];
            if (file) {
                const img = document.createElement('img');
                img.src = URL.createObjectURL(file);
                preview.appendChild(img);
            }
        });
        form.onsubmit = async (e) => {
            e.preventDefault();
            const resultDiv = document.getElementById('result');
            const resultTextDiv = document.getElementById('result-text');
            resultDiv.style.display = 'none';
            resultTextDiv.style.display = 'none';
            resultDiv.textContent = '';
            resultTextDiv.textContent = '';
            const formData = new FormData(form);
            const model = document.getElementById('model').value;
            const res = await fetch(`/predict?model=${model}`, {
                method: 'POST',
                body: formData
            });
            const data = await res.json();
            // Affichage texte lisible
            let mainText = '';
            if (data && typeof data === 'object') {
                if (data.prediction !== undefined && data.label) {
                    mainText = `Résultat : ${data.label} (prédiction = ${data.prediction})`;
                } else if (data.label) {
                    mainText = `Résultat : ${data.label}`;
                } else if (data.prediction !== undefined) {
                    mainText = `Résultat : ${data.prediction}`;
                } else if (data.gan_score) {
                    mainText = `Score GAN : ${data.gan_score}`;
                } else if (data.message) {
                    mainText = data.message;
                } else if (data.result) {
                    mainText = `Résultat : ${data.result}`;
                } else {
                    mainText = 'Résultat reçu.';
                }
            } else {
                mainText = 'Résultat reçu.';
            }
            resultTextDiv.textContent = mainText;
            resultTextDiv.style.display = 'block';
            // Affichage JSON brut
            resultDiv.innerHTML = '<pre>' + JSON.stringify(data, null, 2) + '</pre>';
            resultDiv.style.display = 'block';
        };
        </script>
    </body>
    </html>
    """
