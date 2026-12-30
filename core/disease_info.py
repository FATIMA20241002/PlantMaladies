"""
Dépôt des fiches maladies (data/fiches/*.json).

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsables : Aya El Ghailani (code) - Ibtissam Dhimen (contenu des fiches)
"""

from __future__ import annotations

import json
from pathlib import Path

REQUIRED_FIELDS = ("classe", "plante", "nom", "sain", "symptomes", "causes", "traitements", "source")


def readable_name(cls: str) -> str:
    """Nom de secours quand une fiche manque : Tomato___Late_blight -> 'Tomato - Late blight'."""
    plante, _, maladie = cls.partition("___")
    return f"{plante.replace('_', ' ')} - {maladie.replace('_', ' ').strip()}"


class DiseaseInfoRepository:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self._fiches: dict[str, dict] = {}
        if self.directory.is_dir():
            for f in sorted(self.directory.glob("*.json")):
                data = json.loads(f.read_text(encoding="utf-8"))
                missing = [k for k in REQUIRED_FIELDS if k not in data]
                if missing:
                    raise ValueError(f"Fiche {f.name} incomplète, champs manquants : {missing}")
                self._fiches[data["classe"]] = data

    def classes(self) -> list[str]:
        return sorted(self._fiches)

    def get(self, cls: str) -> dict | None:
        return self._fiches.get(cls)

    def name(self, cls: str) -> str:
        fiche = self._fiches.get(cls)
        return fiche["nom"] if fiche else readable_name(cls)

    def __len__(self) -> int:
        return len(self._fiches)
