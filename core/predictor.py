"""
Prédicteurs : renvoient les classes triées par probabilité décroissante.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)

- TorchPredictor : le vrai modèle, chargé UNE fois depuis le fichier .pt produit
  par training/train.py (architecture + poids + liste des classes).
- DummyPredictor : modèle factice utilisé en développement et dans les tests
  (MODEL_PATH=dummy), pour que l'API et l'interface avancent sans attendre le modèle.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from core.preprocessing import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()


class BasePredictor:
    classes: list[str]
    version: str
    image_size: int = IMAGE_SIZE
    mean = IMAGENET_MEAN
    std = IMAGENET_STD

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, batch: np.ndarray, k: int | None = None) -> list[tuple[str, float]]:
        """batch : (1, 3, H, W) -> [(classe, probabilité), ...] trié, les k premières."""
        probs = self.predict_proba(batch)
        order = np.argsort(probs)[::-1]
        if k is not None:
            order = order[:k]
        return [(self.classes[i], float(probs[i])) for i in order]


class TorchPredictor(BasePredictor):
    def __init__(self, checkpoint_path: str | Path):
        import torch

        from core.models import build_model

        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Modèle introuvable : {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.classes = list(ckpt["classes"])
        self.arch = ckpt["arch"]
        self.version = ckpt.get("version", path.stem)
        self.image_size = int(ckpt.get("image_size", IMAGE_SIZE))
        self.mean = tuple(ckpt.get("mean", IMAGENET_MEAN))
        self.std = tuple(ckpt.get("std", IMAGENET_STD))
        self.model = build_model(self.arch, len(self.classes), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self._torch = torch

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        with self._torch.inference_mode():
            logits = self.model(self._torch.from_numpy(np.ascontiguousarray(batch)))
            return self._torch.softmax(logits, dim=1)[0].numpy()


class DummyPredictor(BasePredictor):
    """Modèle FACTICE (aucune intelligence) pour développer sans le vrai modèle.

    - image majoritairement verte -> une classe avec 90 % de confiance (diagnostic « sûr ») ;
    - autre image -> probabilités presque égales (diagnostic « incertain »).
    """

    def __init__(self, classes: Sequence[str]):
        if not classes:
            raise ValueError("DummyPredictor a besoin d'au moins une classe")
        self.classes = list(classes)
        self.version = "dummy-0.0"

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        n = len(self.classes)
        rgb = batch[0].reshape(3, -1).mean(axis=1) * np.asarray(self.std) + np.asarray(self.mean)
        r, g, b = rgb
        if g > r + 0.03 and g > b + 0.03:  # image « feuille »
            idx = int(r * 1000) % n
            probs = np.full(n, 0.10 / max(n - 1, 1))
            probs[idx] = 0.90 if n > 1 else 1.0
        else:
            probs = np.full(n, 1.0 / n)
            probs[0] += 1e-3
            probs /= probs.sum()
        return probs


def load_predictor(model_path: str, fallback_classes: Sequence[str] = ()) -> BasePredictor:
    """MODEL_PATH=dummy -> modèle factice ; sinon chemin vers le fichier .pt."""
    if model_path.strip().lower() == "dummy":
        return DummyPredictor(fallback_classes)
    return TorchPredictor(model_path)


def read_model_card(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))
