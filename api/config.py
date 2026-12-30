"""
Configuration de l'API, lue dans les variables d'environnement ou le fichier .env.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # "dummy" = modèle factice (développement et tests), sinon chemin du fichier .pt
    model_path: str = "models/efficientnetb0_v1.0.pt"
    model_card_path: str = "models/model_card.json"
    fiches_dir: str = "data/fiches"
    uncertainty_threshold: float = Field(0.76, ge=0.0, le=1.0)
    uncertainty_margin: float = Field(0.15, ge=0.0, le=1.0)
    max_upload_mb: float = Field(5.0, gt=0)

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
