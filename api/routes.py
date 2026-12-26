"""
Endpoints REST de l'API.

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)

  POST /plants/diagnose      -> classe, confiance, top 3, uncertain
  GET  /plants/classes       -> liste des classes reconnues
  GET  /plants/info/{class}  -> fiche maladie (404 si classe inconnue)
  GET  /health               -> état de l'API et version du modèle (503 si modèle non chargé)
"""

from __future__ import annotations

import time

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse

from api.schemas import (
    ClassesResponse,
    ClassItem,
    ClassScore,
    DiagnosisResult,
    DiseaseInfo,
    ErrorResponse,
    HealthStatus,
)
from core.preprocessing import InvalidImageError, UnsupportedFormatError

router = APIRouter()

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/pjpeg", "image/x-png"}
MSG_SAIN = "La feuille semble saine."
MSG_MALADE = "Maladie probable détectée. Consultez la fiche et demandez l'avis d'un expert avant tout traitement."
MSG_INCERTAIN = (
    "Diagnostic incertain : reprenez la photo d'une seule feuille, bien éclairée, sur un fond simple. "
    "Si le doute persiste, consultez un technicien agricole."
)


def _predictor(request: Request):
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Modèle non chargé.")
    return predictor


def _is_healthy(cls: str) -> bool:
    return cls.lower().endswith("healthy")


@router.post(
    "/plants/diagnose",
    response_model=DiagnosisResult,
    tags=["plants"],
    summary="Diagnostiquer une photo de feuille",
    responses={
        400: {"model": ErrorResponse, "description": "Format non supporté ou fichier vide"},
        413: {"model": ErrorResponse, "description": "Fichier trop lourd"},
        422: {"model": ErrorResponse, "description": "Image illisible ou trop petite"},
        503: {"model": ErrorResponse, "description": "Modèle non chargé"},
    },
)
async def diagnose(request: Request, file: UploadFile = File(..., description="Photo JPEG ou PNG, 5 Mo max.")):
    predictor = _predictor(request)
    settings = request.app.state.settings
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Format non supporté : envoyez une image JPEG ou PNG.")

    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"Fichier trop lourd : {settings.max_upload_mb:g} Mo maximum.",
        )
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Le fichier est vide.")

    preprocessor = request.app.state.preprocessor
    try:
        img = preprocessor.load(data)
    except UnsupportedFormatError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except InvalidImageError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    start = time.perf_counter()
    batch = preprocessor.to_array(img)
    ranked = predictor.predict(batch)
    inference_ms = round((time.perf_counter() - start) * 1000)

    repo = request.app.state.fiches
    best_cls, best_p = ranked[0]
    uncertain = request.app.state.policy.is_uncertain([p for _, p in ranked[:2]])
    healthy = _is_healthy(best_cls)
    message = MSG_INCERTAIN if uncertain else (MSG_SAIN if healthy else MSG_MALADE)

    return DiagnosisResult(
        prediction=best_cls,
        label=repo.name(best_cls),
        healthy=healthy,
        confidence=round(best_p, 4),
        uncertain=uncertain,
        message=message,
        top3=[ClassScore(class_=c, label=repo.name(c), confidence=round(p, 4)) for c, p in ranked[:3]],
        model_version=predictor.version,
        inference_ms=inference_ms,
    )


@router.get("/plants/classes", response_model=ClassesResponse, tags=["plants"], summary="Classes reconnues")
def list_classes(request: Request):
    predictor = _predictor(request)
    repo = request.app.state.fiches
    items = []
    for c in predictor.classes:
        fiche = repo.get(c)
        items.append(
            ClassItem(
                class_=c,
                label=repo.name(c),
                plante=fiche["plante"] if fiche else c.split("___")[0],
                healthy=_is_healthy(c),
            )
        )
    return ClassesResponse(count=len(items), classes=items)


@router.get(
    "/plants/info/{class_name}",
    response_model=DiseaseInfo,
    tags=["plants"],
    summary="Fiche d'une maladie",
    responses={404: {"model": ErrorResponse, "description": "Classe inconnue"}},
)
def disease_info(request: Request, class_name: str):
    fiche = request.app.state.fiches.get(class_name)
    if fiche is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Classe inconnue : {class_name}")
    return DiseaseInfo(class_=fiche["classe"], **{k: v for k, v in fiche.items() if k != "classe"})


@router.get(
    "/health",
    response_model=HealthStatus,
    tags=["system"],
    summary="État de l'API",
    responses={503: {"model": HealthStatus, "description": "Modèle non chargé"}},
)
def health(request: Request):
    predictor = request.app.state.predictor
    settings = request.app.state.settings
    body = HealthStatus(
        status="ok" if predictor else "model_not_loaded",
        model_loaded=predictor is not None,
        model_version=predictor.version if predictor else None,
        num_classes=len(predictor.classes) if predictor else 0,
        uncertainty_threshold=request.app.state.policy.threshold,
    )
    if predictor is None:
        return JSONResponse(status_code=503, content=body.model_dump())
    return body
