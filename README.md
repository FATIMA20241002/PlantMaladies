# Détection de maladies des plantes par image

**Projet 09 - Groupe 2** : Ibtissam Dhimen · Aya El Ghailani · Fatima Zahraa El Khayati
**Encadrant** : Othman Yedri Bakkali

Application web qui diagnostique une maladie foliaire à partir de la photo d'une feuille
(tomate, pomme de terre, maïs, pommier : 21 classes). Elle renvoie la maladie probable, un score
de confiance, les 3 classes les plus probables et une fiche informative, et elle **signale les
diagnostics incertains** au lieu de se tromper avec assurance.

> Outil d'aide à la décision : il ne remplace pas l'avis d'un technicien agricole.

## Architecture

Quatre couches indépendantes :

| Couche | Dossier | Rôle |
|---|---|---|
| Interface | `ui/` | page Streamlit qui appelle l'API avec `requests` (ne charge jamais le modèle) |
| API | `api/` | FastAPI : routes, validation des fichiers, erreurs HTTP, Swagger |
| IA | `core/` | prétraitement, prédiction, règle d'incertitude, fiches maladies |
| Données / modèle | `data/`, `models/`, `training/` | données, fiches JSON, modèle versionné, entraînement |

```
plant-disease-app/
├── api/          main.py, routes.py, schemas.py, config.py
├── core/         preprocessing.py, predictor.py, uncertainty.py, models.py, disease_info.py
├── ui/           app.py (Streamlit)
├── training/     prepare_data.py, dataset.py, train.py, evaluate.py
├── data/         download_data.py, fiches/*.json, splits/*.csv, real_photos/, hors_sujet/
├── models/       efficientnetb0_v1.0.pt (Release GitHub), model_card.json
├── reports/      matrices de confusion, F1 par classe, métriques
├── notebooks/    01_exploration, 02_training, 03_evaluation
├── tests/        test_api.py, test_core.py, test_training.py
├── docs/         uml/ (PlantUML + images), cahier des charges, rapport
├── Dockerfile.api, Dockerfile.ui, docker-compose.yml
└── requirements*.txt, download_model.py, .env.example
```

## Installation (développement)

Python 3.12 ou 3.13 obligatoire (numpy 2.5 et scikit-learn 1.10 ne fonctionnent plus en 3.11).

```bash
python -m venv .venv
source .venv/bin/activate              # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                   # Windows : copy .env.example .env
```

## 1. Données

PlantVillage (Hughes & Salathé, 2015), licence **CC BY-SA 4.0** :
https://github.com/spMohanty/PlantVillage-Dataset
Sous-ensemble retenu : 4 espèces, 21 classes, 27 335 images (Git doit être installé).

```bash
python data/download_data.py           # environ 465 Mo, quelques dizaines de secondes
python -m training.prepare_data        # retire les doublons, découpage stratifié 70 / 15 / 15
```

Les classes sont très déséquilibrées (152 à 5 357 images) : découpage stratifié, perte pondérée
et F1 macro comme métrique principale.

## 2. Entraînement (Google Colab, GPU)

Ouvrir `notebooks/02_training.ipynb` dans Colab (Exécution > Modifier le type d'exécution > GPU),
cloner le dépôt, télécharger les données, puis exécuter. Ou en ligne de commande :

```bash
python -m training.train --arch mobilenet_v2
python -m training.train --arch efficientnet_b0
python -m training.evaluate --model models/efficientnetb0_v1.0.pt \
    --real-dir data/real_photos --ood-dir data/hors_sujet --write-card
```

`evaluate` calcule le F1 par classe, la matrice de confusion, le temps d'inférence et le **seuil
d'incertitude** conseillé, à recopier dans `.env` (`UNCERTAINTY_THRESHOLD`).
Le modèle retenu, **EfficientNet-B0**, est publié dans une Release GitHub puis récupéré avec :

```bash
python download_model.py --url https://github.com/FATIMA20241002/PlantMaladies/releases/download/v1.0/efficientnetb0_v1.0.pt
```

## Résultats

Deux modèles entraînés sur Google Colab, évalués sur le jeu de test (4 098 images jamais vues à
l'entraînement) :

| Modèle | F1 macro | Exactitude | Temps d'inférence (CPU) | Taille |
|---|---|---|---|---|
| **EfficientNet-B0 (retenu)** | **0,964** | **96,8 %** | 36,6 ms | 16,4 Mo |
| MobileNetV2 | 0,950 | 95,7 % | **23,9 ms** | **9,2 Mo** |

- **Choix** : EfficientNet-B0 a le meilleur F1 macro et reste très en dessous de la limite de 1 s par image.
- **Classe la plus faible** : Tomate - Alternariose (`Tomato___Early_blight`), F1 de 0,85.
- **Seuil d'incertitude** : 0,76. Sur le jeu de validation, la règle d'incertitude signale 62 % des
  erreurs, et 5 % des bonnes réponses à tort. Les 38 % d'erreurs restantes ne sont pas signalées.
- **Matrice de confusion** : [reports/confusion_efficientnetb0-v1.0.png](reports/confusion_efficientnetb0-v1.0.png)
  (autres graphiques et métriques dans [reports/](reports/)).

### Hors laboratoire (EfficientNet-B0)

| Jeu d'images | Exactitude | Signalées incertaines |
|---|---|---|
| Laboratoire : test PlantVillage (4 098) | 96,8 % | - |
| Photos au champ : PlantDoc (140, 16 classes sur 21) | **20,7 %** | 64,3 % |
| Images hors sujet (5) | - | 3 sur 5 (objectif : toutes) |

Le modèle n'est donc **pas fiable sur des photos prises au champ** (voir [Limites](#limites)).
Les photos ne sont pas dans le dépôt : source, licence (CC BY 4.0) et correspondance des classes dans
[data/real_photos/README.md](data/real_photos/README.md).

## 3. Lancer l'application

```bash
uvicorn api.main:app --reload          # API      : http://localhost:8000/docs
streamlit run ui/app.py                # interface : http://localhost:8501
```

Sans modèle (développement, démonstration) : `MODEL_PATH=dummy` dans `.env` lance un **modèle
factice** (image verte = diagnostic sûr, autre image = diagnostic incertain).

### Avec Docker

```bash
docker compose up --build              # API sur le port 8000, interface sur le port 8501
MODEL_PATH=dummy docker compose up --build   # démonstration sans modèle
```

## API

| Méthode | Endpoint | Rôle | Erreurs |
|---|---|---|---|
| POST | `/plants/diagnose` | classe, confiance, top 3, `uncertain` | 400 format/fichier vide · 413 > 5 Mo · 422 image illisible ou trop petite · 503 modèle absent |
| GET | `/plants/classes` | classes reconnues | 503 |
| GET | `/plants/info/{class}` | fiche : symptômes, causes, traitements, source | 404 classe inconnue |
| GET | `/health` | état de l'API et version du modèle | 503 modèle non chargé |

Exemple de réponse de `/plants/diagnose` :

```json
{
  "prediction": "Tomato___Late_blight",
  "label": "Tomate - Mildiou",
  "healthy": false,
  "confidence": 0.9974,
  "uncertain": false,
  "message": "Maladie probable détectée. Consultez la fiche et demandez l'avis d'un expert avant tout traitement.",
  "top3": [
    {"class": "Tomato___Late_blight", "label": "Tomate - Mildiou", "confidence": 0.9974},
    {"class": "Tomato___Early_blight", "label": "Tomate - Alternariose", "confidence": 0.0011},
    {"class": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "label": "Tomate - Virus de l'enroulement jaune (TYLCV)", "confidence": 0.0005}
  ],
  "model_version": "efficientnetb0-v1.0",
  "inference_ms": 175
}
```

**Règle d'incertitude** : `uncertain = true` si la confiance est sous le seuil (0,76 par défaut,
calibré sur la validation) ou si l'écart entre les deux premières classes est inférieur à 0,15.

## Tests

```bash
pytest                                 # 50 tests, couverture de api/ et core/ affichée
```

Cas couverts : image valide (JPEG, PNG), image hors sujet (incertaine), PDF, fichier vide,
image corrompue ou tronquée, GIF déguisé en JPEG, image 1 × 1, fichier de 6 Mo, modèle absent,
vrai modèle PyTorch, fiches maladies, découpage des données.

## Équipe

| Membre | Rôle | Fichiers principaux |
|---|---|---|
| Ibtissam Dhimen | Data / modèle | `data/download_data.py`, `data/fiches/`, `training/`, `core/models.py`, `notebooks/` |
| Aya El Ghailani | Backend | `api/`, `core/preprocessing.py`, `core/predictor.py`, `core/uncertainty.py`, `tests/` |
| Fatima Zahraa El Khayati | Chef de projet / DevOps + interface | `ui/app.py`, Docker, `docs/uml/`, `download_model.py`, README |

Règles Git : une branche par fonctionnalité, pull request relue par une autre membre avant la
fusion dans `main`, chacune commite son propre travail.

## Limites

PlantVillage contient des photos de feuilles isolées sur fond uni, prises en laboratoire : les
performances s'effondrent sur des photos prises au champ (fond chargé, lumière naturelle, plusieurs
feuilles). Mesures sur 140 photos de PlantDoc, qui ne sont pas des photos de l'équipe :

- **Exactitude** : 20,7 %, contre 96,8 % en laboratoire.
- **Règle d'incertitude** : elle signale 64,3 % des photos, mais un diagnostic présenté comme sûr
  n'est correct que 19 fois sur 50.
- **Classes jamais reconnues** : 7 sur 16, dont Tomate saine, Rouille commune du maïs et Rouille du pommier.
- **Images hors sujet** : 2 sur 5 reçoivent un diagnostic présenté comme sûr.

Ces effectifs sont petits (140 photos, 5 images hors sujet) : ce sont des ordres de grandeur. Piste
d'amélioration : ajouter des photos prises au champ à l'entraînement, différentes de ces 140 photos de test.
