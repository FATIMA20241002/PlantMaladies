"""
Préparation des données : suppression des doublons + découpage stratifié 70 / 15 / 15.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Ibtissam Dhimen (Data / modèle)

Utilisation (depuis la racine du projet, après data/download_data.py) :
    python -m training.prepare_data

Résultat :
    data/splits/train.csv, val.csv, test.csv   (colonnes : path, label)
    data/splits/split_report.json              (doublons retirés, effectifs par classe)

Doublons : deux fichiers dont le contenu est identique (même empreinte MD5).
  - même classe   -> on garde un seul fichier ;
  - classes différentes -> étiquette contradictoire, on retire tous les exemplaires.
Ainsi, aucune image ne peut se retrouver à la fois dans le train et dans le test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(raw_dir: Path) -> list[tuple[Path, str]]:
    items = []
    for cls_dir in sorted(d for d in raw_dir.iterdir() if d.is_dir()):
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in IMAGE_EXT:
                items.append((f, cls_dir.name))
    return items


def deduplicate(items):
    by_hash = defaultdict(list)
    for path, label in items:
        by_hash[md5(path)].append((path, label))
    kept, same_class, conflicts = [], 0, 0
    for group in by_hash.values():
        labels = {lbl for _, lbl in group}
        if len(labels) > 1:
            conflicts += len(group)
            continue
        same_class += len(group) - 1
        kept.append(group[0])
    return kept, same_class, conflicts


def split(items, val=0.15, test=0.15, seed=42):
    paths = [p for p, _ in items]
    labels = [lbl for _, lbl in items]
    p_train, p_rest, y_train, y_rest = train_test_split(
        paths, labels, test_size=val + test, stratify=labels, random_state=seed
    )
    p_val, p_test, y_val, y_test = train_test_split(
        p_rest, y_rest, test_size=test / (val + test), stratify=y_rest, random_state=seed
    )
    return {"train": (p_train, y_train), "val": (p_val, y_val), "test": (p_test, y_test)}


def write_csv(path: Path, paths, labels, root: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label"])
        for p, y in sorted(zip(paths, labels)):
            p = Path(os.path.abspath(p))  # sans suivre les liens symboliques
            # chemin relatif à la racine du projet si possible (portable), sinon absolu
            w.writerow([p.relative_to(root).as_posix() if p.is_relative_to(root) else p.as_posix(), y])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/plantvillage")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/splits")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if not args.raw_dir.is_dir():
        raise SystemExit(f"{args.raw_dir} introuvable : lancez d'abord python data/download_data.py")
    items = scan(args.raw_dir)
    print(f"{len(items)} images trouvées dans {len(set(l for _, l in items))} classes")
    kept, same_class, conflicts = deduplicate(items)
    print(f"Doublons retirés : {same_class} (même classe), {conflicts} (classes contradictoires)")

    parts = split(kept, args.val, args.test, args.seed)
    root = ROOT
    report = {
        "seed": args.seed,
        "images_initiales": len(items),
        "doublons_meme_classe": same_class,
        "doublons_conflits": conflicts,
        "images_gardees": len(kept),
        "effectifs": {},
    }
    for name, (paths, labels) in parts.items():
        write_csv(args.out_dir / f"{name}.csv", paths, labels, root)
        report["effectifs"][name] = dict(sorted(Counter(labels).items()))
        print(f"  {name:<5} : {len(paths):>6} images")
    (args.out_dir / "split_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Fichiers écrits dans {args.out_dir}")
    return report


if __name__ == "__main__":
    main()
