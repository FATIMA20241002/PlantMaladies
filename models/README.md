# Modèles

| Fichier | Rôle |
|---|---|
| `mobilenetv2_v1.0.pt` | modèle figé (jalon J2) : architecture, poids et liste des classes |
| `mobilenetv2_v1.0_history.json` | pertes et précisions par époque |
| `model_card.json` | date, données, métriques (F1, temps d'inférence), seuil d'incertitude |

Les fichiers `.pt` ne sont pas versionnés dans Git (trop lourds) : ils sont publiés dans les
Releases GitHub et récupérés avec `python download_model.py --url <lien>`.

Responsable : Ibtissam Dhimen.
