"""
Point d'entrée de l'API FastAPI.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)

Lancement :  uvicorn api.main:app --reload
Swagger   :  http://localhost:8000/docs

Le modèle est chargé UNE seule fois au démarrage (lifespan). S'il est absent,
l'API démarre quand même : /health répond 503 et /plants/diagnose aussi.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.config import Settings, get_settings
from api.routes import router
from core.disease_info import DiseaseInfoRepository
from core.predictor import load_predictor
from core.preprocessing import ImagePreprocessor
from core.uncertainty import UncertaintyPolicy

logger = logging.getLogger("plant-disease-api")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.fiches = DiseaseInfoRepository(settings.fiches_dir)
        app.state.policy = UncertaintyPolicy(settings.uncertainty_threshold, settings.uncertainty_margin)
        try:
            app.state.predictor = load_predictor(settings.model_path, app.state.fiches.classes())
            p = app.state.predictor
            app.state.preprocessor = ImagePreprocessor(p.image_size, p.mean, p.std)
            logger.info("Modèle chargé : %s (%d classes)", p.version, len(p.classes))
        except Exception as exc:  # l'API reste joignable pour signaler le problème
            logger.error("Impossible de charger le modèle (%s) : %s", settings.model_path, exc)
            app.state.predictor = None
            app.state.preprocessor = ImagePreprocessor()
        yield

    app = FastAPI(
        title="API - Détection de maladies des plantes",
        description=(
            "Diagnostic d'une maladie foliaire à partir d'une photo de feuille "
            "(tomate, pomme de terre, maïs, pomme). Outil d'aide à la décision : "
            "il ne remplace pas l'avis d'un expert."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
