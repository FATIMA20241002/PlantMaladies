"""
Règle d'incertitude : l'application doit dire honnêtement quand elle n'est pas sûre.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend) - seuil calibré par Ibtissam Dhimen
(training/evaluate.py écrit la valeur conseillée dans models/model_card.json).

Une prédiction est « incertaine » si :
  - la confiance de la première classe est sous le seuil (0,6 par défaut), ou
  - l'écart entre la première et la deuxième classe est trop faible (0,15 par défaut).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class UncertaintyPolicy:
    threshold: float = 0.6
    min_margin: float = 0.15

    def __post_init__(self):
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold doit être entre 0 et 1")
        if not 0.0 <= self.min_margin <= 1.0:
            raise ValueError("min_margin doit être entre 0 et 1")

    def is_uncertain(self, probabilities: Sequence[float]) -> bool:
        """probabilities : probabilités triées par ordre décroissant (au moins une)."""
        if not probabilities:
            return True
        top1 = probabilities[0]
        top2 = probabilities[1] if len(probabilities) > 1 else 0.0
        return top1 < self.threshold or (top1 - top2) < self.min_margin
