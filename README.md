# Détection de maladies des plantes par image

Projet 09 - Groupe 2 : Ibtissam Dhimen, Aya El Ghailani, Fatima Zahraa El Khayati

Encadrant : Othman Yedri Bakkali


Application qui diagnostique une maladie foliaire à partir d'une photo de feuille :
classe probable, score de confiance, top 3, fiche informative, et alerte si l'image est incertaine.

# Structure du dépôt

```
plant-disease-app/
├── api/        main.py, routes.py, schemas.py, config.py
├── core/       preprocessing.py, predictor.py, uncertainty.py
├── ui/         app.py (Streamlit)
├── data/       fiches/*.json, download_data.py
├── models/     mobilenetv2_v1.0.pt, model_card.json
├── notebooks/  01_exploration, 02_training, 03_evaluation
├── tests/      test_api.py, test_core.py
├── docs/       UML, rapport
├── Dockerfile.api, Dockerfile.ui, docker-compose.yml
└── requirements.txt, README.md, .env.example
```

## Installation (développement)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env               # Windows : copy .env.example .env
python data/download_data.py       # télécharge les 4 espèces retenues (21 classes)
```

## Données

PlantVillage (Hughes & Salathé, 2015), licence CC BY-SA 4.0 :
https://github.com/spMohanty/PlantVillage-Dataset
Sous-ensemble retenu : tomate, pomme de terre, maïs, pomme (21 classes, 27 335 images).

## Lancement avec Docker

À compléter en semaine 2 : `docker compose up`

## Règles Git

- Une branche par fonctionnalité (`feature/api-diagnose`, `feature/ui-streamlit`...)
- Pull request relue par une autre membre avant la fusion dans `main`
- Chacune commite son propre travail, avec des messages clairs
