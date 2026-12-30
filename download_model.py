"""
download_model.py - Récupère le modèle entraîné publié dans les Releases GitHub.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Fatima Zahraa El Khayati (DevOps)

Le fichier .pt est trop lourd pour Git : il est publié une fois dans une Release
(ex. tag v1.0) puis téléchargé par chaque membre et par Docker.

Utilisation :
    python download_model.py --url https://github.com/FATIMA20241002/PlantMaladies/releases/download/v1.0/efficientnetb0_v1.0.pt
    # ou : MODEL_URL=<url> python download_model.py
"""

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description="Télécharge le modèle dans models/.")
    ap.add_argument("--url", default=os.getenv("MODEL_URL"), help="lien de téléchargement du fichier .pt")
    ap.add_argument("--out", type=Path, default=None, help="chemin de sortie (défaut : models/<nom du fichier>)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    if not args.url:
        sys.exit("Indiquez le lien du modèle : --url <lien> ou variable MODEL_URL.")
    out = args.out or ROOT / "models" / args.url.rstrip("/").split("/")[-1]
    if out.exists() and not args.force:
        print(f"{out} existe déjà (utilisez --force pour le remplacer).")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    print(f"Téléchargement de {args.url} ...")
    with urllib.request.urlopen(args.url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(out)
    print(f"Modèle enregistré : {out} ({out.stat().st_size / 1e6:.1f} Mo)")
    return out


if __name__ == "__main__":
    main()
