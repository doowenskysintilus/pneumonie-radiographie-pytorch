
# pneumonia-xray-pytorch

Détection de la pneumonie sur radios thoraciques avec PyTorch.

## 🚀 Fonctionnalités principales
- Entraînement et évaluation de plusieurs modèles (CNN, VAE, GAN, autoencoder, denoise autoencoder)
- Pipelines reproductibles pour l'entraînement et l'inférence
- API FastAPI pour la prédiction
- Gestion centralisée des arguments et de la configuration
- Validation et transformation des données

## 📁 Structure du projet
- `data/` : Données brutes, traitées, externes
- `notebooks/` : Notebooks d'exploration
- `src/` : Code source (ingestion, transformation, features, validation)
- `models/` : Scripts d'entraînement, évaluation, prédiction
- `pipelines/` : Pipelines d'entraînement et d'inférence
- `api/` : API FastAPI
- `entity/` : Entités de configuration
- `reports/`, `logs/`, `tests/` : Rapports, logs, tests

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

## 🏁 Utilisation rapide

### Entraînement/évaluation d'un modèle (exemple VAE)
```bash
python models/train_eval_all.py --model vae --epochs 10
```

Modèles disponibles : `cnn`, `vae`, `gan`, `autoencoder`, `denoise_autoencoder`

### Lancer le pipeline d'entraînement complet
```bash
python pipelines/training_pipeline.py
```

### Lancer le pipeline d'inférence
```bash
python pipelines/inference_pipeline.py
```


### Lancer l'API FastAPI
```bash
uvicorn api.app:app --reload
```



### Aperçu du dataset

Le dataset utilisé est disponible sur Kaggle : [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia?select=chest_xray)

Quelques exemples d'images du dataset :

<p align="center">
	<img src="notebooks/apperçu data.png" alt="Aperçu data" width="220"/>
	<img src="notebooks/apperçu data1.png" alt="Aperçu data 1" width="220"/>
	<img src="notebooks/apperçu data2.png" alt="Aperçu data 2" width="220"/>
</p>

### Utiliser l'interface web de prédiction

Une interface moderne et conviviale est disponible sur [http://localhost:8000/ui](http://localhost:8000/ui) :

- Téléversez une image radio pulmonaire (JPG/PNG)
- Choisissez le modèle à utiliser (CNN, VAE, GAN, etc.)
- Cliquez sur "Prédire"
- Le résultat s'affiche sous deux formes :
		- **Texte lisible** (ex : `Résultat : NORMAL (prédiction = 0)` ou `Score GAN : ...`)
		- **JSON brut** pour les détails techniques

<p align="center">
	<img src="notebooks/UI.png" alt="Aperçu UI" width="350"/>
</p>

Cette interface facilite l'utilisation pour tous, sans besoin de requêtes API manuelles.

## 📦 Dépendances principales
Voir `requirements.txt` pour la liste complète.

- torch, torchvision
- numpy, pandas, matplotlib
- fastapi, uvicorn
- scikit-learn, pytest

## 📝 Licence
Projet open-source sous licence MIT.

---

*Projet pédagogique pour la détection de la pneumonie sur radios thoraciques.*

# pneumonia-xray-pytorch

Détection de la pneumonie sur radios thoraciques avec PyTorch.

## 🚀 Fonctionnalités principales
- Entraînement et évaluation de plusieurs modèles (CNN, VAE, GAN, autoencoder, denoise autoencoder)
- Pipelines reproductibles pour l'entraînement et l'inférence
- API FastAPI pour la prédiction
- Gestion centralisée des arguments et de la configuration
- Validation et transformation des données

## 📁 Structure du projet
- `data/` : Données brutes, traitées, externes
- `notebooks/` : Notebooks d'exploration
- `src/` : Code source (ingestion, transformation, features, validation)
- `models/` : Scripts d'entraînement, évaluation, prédiction
- `pipelines/` : Pipelines d'entraînement et d'inférence
- `api/` : API FastAPI
- `entity/` : Entités de configuration
- `reports/`, `logs/`, `tests/` : Rapports, logs, tests

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

## 🏁 Utilisation rapide

### Entraînement/évaluation d'un modèle (exemple VAE)
```bash
python models/train_eval_all.py --model vae --epochs 10
```

Modèles disponibles : `cnn`, `vae`, `gan`, `autoencoder`, `denoise_autoencoder`

### Lancer le pipeline d'entraînement complet
```bash
python pipelines/training_pipeline.py
```

### Lancer le pipeline d'inférence
```bash
python pipelines/inference_pipeline.py
```

### Lancer l'API FastAPI
```bash
uvicorn api.app:app --reload
```

## 📦 Dépendances principales
Voir `requirements.txt` pour la liste complète.

- torch, torchvision
- numpy, pandas, matplotlib
- fastapi, uvicorn
- scikit-learn, pytest

## 📝 Licence
Projet open-source sous licence MIT.

---

*Projet pédagogique pour la détection de la pneumonie sur radios thoraciques.*
