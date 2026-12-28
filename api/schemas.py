"""
Schémas Pydantic des réponses de l'API (ils apparaissent aussi dans Swagger, /docs).

Projet 09 - Détection de maladies des plantes par image (Groupe 2)
Responsable : Aya El Ghailani (Backend)
"""

from pydantic import BaseModel, ConfigDict, Field


class ClassScore(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    class_: str = Field(alias="class", examples=["Tomato___Late_blight"])
    label: str = Field(examples=["Tomate - Mildiou"])
    confidence: float = Field(ge=0.0, le=1.0, examples=[0.93])


class DiagnosisResult(BaseModel):
    prediction: str = Field(examples=["Tomato___Late_blight"])
    label: str = Field(examples=["Tomate - Mildiou"])
    healthy: bool
    confidence: float = Field(ge=0.0, le=1.0)
    uncertain: bool
    message: str
    top3: list[ClassScore]
    model_version: str
    inference_ms: int


class ClassItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    class_: str = Field(alias="class")
    label: str
    plante: str
    healthy: bool


class ClassesResponse(BaseModel):
    count: int
    classes: list[ClassItem]


class DiseaseInfo(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    class_: str = Field(alias="class")
    plante: str
    nom: str
    nom_scientifique: str | None = None
    sain: bool
    symptomes: str
    causes: str
    traitements: str
    prevention: str | None = None
    source: str
    avertissement: str | None = None


class HealthStatus(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
    num_classes: int
    uncertainty_threshold: float


class ErrorResponse(BaseModel):
    detail: str
