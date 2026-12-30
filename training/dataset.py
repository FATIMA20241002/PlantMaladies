"""
Jeu de données PyTorch lu depuis les fichiers data/splits/*.csv, et transformations.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Ibtissam Dhimen (Data / modèle)
"""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from core.preprocessing import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

ROOT = Path(__file__).resolve().parents[1]


def read_split(csv_path: Path, limit_per_class: int | None = None) -> list[tuple[str, str]]:
    rows, seen = [], {}
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n = seen.get(row["label"], 0)
            if limit_per_class is None or n < limit_per_class:
                rows.append((row["path"], row["label"]))
                seen[row["label"]] = n + 1
    return rows


def train_transform(size: int = IMAGE_SIZE):
    """Augmentation sur le train uniquement : rotation, flips, luminosité, recadrage aléatoire."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.25, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size: int = IMAGE_SIZE):
    """Identique au prétraitement de l'API (core/preprocessing.py) : 224 x 224 + normalisation."""
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class PlantDataset(Dataset):
    def __init__(self, rows, classes, transform, root: Path = ROOT):
        self.rows = rows
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.transform = transform
        self.root = Path(root)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, label = self.rows[i]
        img = Image.open(self.root / path).convert("RGB")
        return self.transform(img), self.class_to_idx[label]
