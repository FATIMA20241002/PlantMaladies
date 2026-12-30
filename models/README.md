# Modèles

| Fichier | Rôle |
|---|---|
| `efficientnetb0_v1.0.pt` | **modèle retenu** (EfficientNet-B0, F1 macro 0,964) : architecture, poids et liste des classes |
| `mobilenetv2_v1.0.pt` | modèle comparé (MobileNetV2, F1 macro 0,950) |
| `*_history.json` | pertes et précisions par époque, pour chaque modèle |
| `model_card.json` | fiche du modèle retenu : date, données, métriques (F1, temps d'inférence), seuil d'incertitude (0,76) |

Les fichiers `.pt` ne sont pas versionnés dans Git (trop lourds) : ils sont publiés dans les
Releases GitHub et récupérés avec `python download_model.py --url <lien>`.

Responsable : Ibtissam Dhimen.
