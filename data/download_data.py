"""
download_data.py - Téléchargement du jeu de données PlantVillage
Projet 09 : Détection de maladies des plantes par image (Groupe 2)
Responsable : Ibtissam Dhimen (Data / modèle) - Tâche 1, semaine 1

Source  : PlantVillage (Hughes & Salathé, 2015), dépôt GitHub spMohanty/PlantVillage-Dataset
Licence : CC BY-SA 4.0 (à citer dans le README du projet)

Le script ne télécharge que les dossiers utiles (sparse checkout Git),
pas les ~54 000 images du jeu complet.

Utilisation (depuis la racine du projet) :
    python data/download_data.py --dry-run        # affiche les classes et le nombre d'images, sans rien télécharger
    python data/download_data.py                  # télécharge les 4 espèces retenues (21 classes)
    python data/download_data.py --species Tomato # une seule espèce
    python data/download_data.py --all            # les 14 espèces (38 classes)
    python data/download_data.py --from-dir ~/Downloads/plantvillage/color
                                                  # utilise une copie déjà téléchargée (ex. Kaggle)

Résultat :
    data/raw/plantvillage/<Classe>/*.jpg
    data/raw/dataset_info.json   (source, licence, classes, nombre d'images)

Prérequis : Python 3.9+ et Git installé (git --version).
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

REPO_URL = "https://github.com/spMohanty/PlantVillage-Dataset"
REPO_SUBDIR = "raw/color"  # images couleur ; le dépôt contient aussi grayscale/ et segmented/
LICENCE = "CC BY-SA 4.0"
CITATION = (
    "Hughes, D. P., & Salathé, M. (2015). An open access repository of images on "
    "plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060"
)

# Espèces retenues dans le cahier des charges (section 3.1) : 21 classes.
# Le préfixe correspond au début du nom de dossier PlantVillage (avant "___").
ESPECES_RETENUES = ["Apple", "Corn_(maize)", "Potato", "Tomato"]

IMAGE_EXT = {".jpg", ".jpeg", ".png"}
DATA_DIR = Path(__file__).resolve().parent
DEST_DIR = DATA_DIR / "raw" / "plantvillage"
INFO_FILE = DATA_DIR / "raw" / "dataset_info.json"


def run(cmd, cwd=None):
    """Lance une commande Git et arrête le script avec un message clair en cas d'erreur."""
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"Erreur pendant : {' '.join(cmd)}\n{result.stderr.strip()}")
    return result.stdout


def check_git():
    if shutil.which("git") is None:
        sys.exit("Git n'est pas installé. Installez-le (https://git-scm.com) ou utilisez --from-dir.")


def espece_de(classe):
    return classe.split("___")[0]


def nom_lisible(classe):
    """Tomato___Late_blight -> 'Tomato - Late blight'"""
    plante, _, maladie = classe.partition("___")
    return f"{plante.replace('_', ' ')} - {maladie.replace('_', ' ').strip()}"


def filtrer(classes, especes):
    if especes is None:  # --all
        return sorted(classes)
    return sorted(c for c in classes if espece_de(c) in especes)


def lister_depot(tmp):
    """Clone 'léger' du dépôt : récupère l'arborescence sans les images."""
    print(f"Connexion à {REPO_URL} ...")
    run(["git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1", "--quiet",
         REPO_URL, str(tmp)])
    fichiers = run(["git", "ls-tree", "-r", "--name-only", "HEAD", REPO_SUBDIR], cwd=tmp).splitlines()
    comptes = {}
    for f in fichiers:
        parts = f.split("/")
        if len(parts) == 4 and Path(parts[3]).suffix.lower() in IMAGE_EXT:
            comptes[parts[2]] = comptes.get(parts[2], 0) + 1
    return comptes


def telecharger_depuis_git(classes, tmp):
    """Télécharge uniquement les dossiers des classes choisies (sparse checkout)."""
    run(["git", "sparse-checkout", "init", "--no-cone"], cwd=tmp)
    motifs = "\n".join(f"/{REPO_SUBDIR}/{c}/" for c in classes) + "\n"
    (Path(tmp) / ".git" / "info" / "sparse-checkout").write_text(motifs, encoding="utf-8")
    print(f"Téléchargement de {len(classes)} classes (cela peut prendre quelques minutes) ...")
    run(["git", "checkout", "--quiet", "HEAD"], cwd=tmp)
    return Path(tmp) / REPO_SUBDIR


def copier(source_dir, classes):
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    comptes = {}
    for c in classes:
        src = Path(source_dir) / c
        if not src.is_dir():
            print(f"  ! classe absente de la source : {c}")
            continue
        dst = DEST_DIR / c
        dst.mkdir(exist_ok=True)
        n = 0
        for img in src.iterdir():
            if img.suffix.lower() in IMAGE_EXT:
                shutil.copy2(img, dst / img.name)
                n += 1
        comptes[c] = n
        print(f"  {c:<55} {n:>5} images")
    return comptes


def ecrire_info(comptes, especes):
    INFO_FILE.parent.mkdir(parents=True, exist_ok=True)
    info = {
        "dataset": "PlantVillage (images couleur)",
        "source": REPO_URL,
        "licence": LICENCE,
        "citation": CITATION,
        "date_telechargement": date.today().isoformat(),
        "especes": sorted({espece_de(c) for c in comptes}) if especes is None else especes,
        "nb_classes": len(comptes),
        "nb_images": sum(comptes.values()),
        "classes": [
            {"classe": c, "nom_lisible": nom_lisible(c), "nb_images": n}
            for c, n in sorted(comptes.items())
        ],
    }
    INFO_FILE.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return info


def afficher_resume(comptes):
    total = sum(comptes.values())
    print(f"\n{len(comptes)} classes, {total} images au total")
    mini = min(comptes, key=comptes.get)
    maxi = max(comptes, key=comptes.get)
    print(f"Classe la plus petite : {mini} ({comptes[mini]} images)")
    print(f"Classe la plus grande : {maxi} ({comptes[maxi]} images)")
    if comptes[maxi] > 5 * comptes[mini]:
        print("Attention : classes déséquilibrées -> découpage stratifié et F1 macro indispensables.")


def main():
    parser = argparse.ArgumentParser(description="Télécharge le sous-ensemble PlantVillage du projet.")
    groupe = parser.add_mutually_exclusive_group()
    groupe.add_argument("--species", nargs="+", metavar="ESPECE",
                        help=f"espèces à garder (défaut : {' '.join(ESPECES_RETENUES)})")
    groupe.add_argument("--all", action="store_true", help="garder les 38 classes")
    parser.add_argument("--dry-run", action="store_true",
                        help="afficher les classes et le nombre d'images sans télécharger")
    parser.add_argument("--from-dir", type=Path,
                        help="dossier PlantVillage déjà téléchargé (contenant un sous-dossier par classe)")
    parser.add_argument("--force", action="store_true", help="remplacer data/raw/plantvillage s'il existe")
    args = parser.parse_args()

    especes = None if args.all else (args.species or ESPECES_RETENUES)

    if DEST_DIR.exists() and any(DEST_DIR.iterdir()) and not args.dry_run:
        if not args.force:
            sys.exit(f"{DEST_DIR} existe déjà. Relancez avec --force pour le remplacer.")
        shutil.rmtree(DEST_DIR)

    # Cas 1 : copie locale déjà téléchargée (Kaggle, clé USB...)
    if args.from_dir:
        source = args.from_dir.expanduser()
        if not source.is_dir():
            sys.exit(f"Dossier introuvable : {source}")
        classes = filtrer([d.name for d in source.iterdir() if d.is_dir()], especes)
        if not classes:
            sys.exit("Aucune classe correspondante dans ce dossier.")
        if args.dry_run:
            comptes = {c: sum(1 for f in (source / c).iterdir() if f.suffix.lower() in IMAGE_EXT)
                       for c in classes}
            for c in classes:
                print(f"  {c:<55} {comptes[c]:>5} images")
            afficher_resume(comptes)
            return
        comptes = copier(source, classes)
    # Cas 2 : téléchargement depuis GitHub
    else:
        check_git()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp) / "plantvillage"
            disponibles = lister_depot(tmp)
            classes = filtrer(disponibles, especes)
            if not classes:
                sys.exit(f"Aucune classe trouvée pour : {especes}")
            if args.dry_run:
                comptes = {c: disponibles[c] for c in classes}
                for c in classes:
                    print(f"  {c:<55} {comptes[c]:>5} images")
                afficher_resume(comptes)
                return
            source = telecharger_depuis_git(classes, tmp)
            comptes = copier(source, classes)

    if not comptes:
        sys.exit("Aucune image copiée.")
    afficher_resume(comptes)
    ecrire_info(comptes, especes)
    print(f"\nImages : {DEST_DIR}")
    print(f"Fiche  : {INFO_FILE}")


if __name__ == "__main__":
    main()
