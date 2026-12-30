# Tâche 1 - Ibtissam Dhimen : télécharger PlantVillage et écrire download_data.py

## Contenu
- `data/download_data.py` : télécharge uniquement les classes utiles depuis le dépôt GitHub de PlantVillage (pas les 54 000 images).
- `data/raw/dataset_info.json` : fiche générée par le script (source, licence, 21 classes, nombre d'images).

## Utilisation (depuis la racine du projet, Git installé)
```bash
python data/download_data.py --dry-run   # voir les classes sans télécharger
python data/download_data.py             # 4 espèces, 21 classes, environ 465 Mo
```
Options : `--species Tomato`, `--all` (38 classes), `--from-dir <dossier>` (copie déjà téléchargée, ex. Kaggle), `--force`.

## Résultat obtenu (testé le 10/12/2026)
21 classes, 27 335 images, téléchargées en environ 25 secondes.
- Plus petite classe : Potato___healthy (152 images)
- Plus grande classe : Tomato___Tomato_Yellow_Leaf_Curl_Virus (5 357 images)

Les classes sont très déséquilibrées (rapport de 1 à 35) : le découpage stratifié 70/15/15
et le F1 macro prévus dans le cahier des charges sont indispensables.

## Prochaine tâche (semaine 1)
Explorer les données dans `notebooks/01_exploration.ipynb`, retirer les doublons et faire le découpage stratifié.
